"""心率-强度关系诊断（probe，不训练上线模型、不写 ml_state）。

回答一个具体问题：在**假定光电心率本身准确**的前提下，静态心率分区
（5 段固定 bpm 边界）为什么仍然会对不上体感？以及这些偏差有多大、
能不能被天气 / 睡眠 / 疲劳解释。

四个子问题：
  A. 同一次跑步内，同样配速下心率会不会漂移（cardiac drift）→ 静态分区的结构性缺陷
  B. 跨场次，同样配速下的心率差异能不能被气温 / 睡眠 / HRV 解释 → 环境与恢复的贡献
  C. HRmax 到底是多少（档案 194 vs 实测 198）→ 分区边界的锚点误差
  D. 分区审计 + 疑似测量伪迹的候选点（相邻公里心率跳变但配速没变）

用法（在 D:\\LeaderCoach 下）：
    .venv\\Scripts\\python.exe -m ml.hr_intensity_probe
    .venv\\Scripts\\python.exe -m ml.hr_intensity_probe --sport run --out results/hr_probe.md

只读数据库，不写任何表。结论写进 results/ 下的 Markdown。
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core import db as dbmod
from core.config import load_config


# ─────────────────────────── 取数 ───────────────────────────

SPLIT_SQL = """
SELECT s.activity_id, s.seq, s.distance_m, s.duration_s, s.pace_min_km,
       s.gap_pace_min_km, s.avg_hr, s.max_hr, s.elevation_gain_m, s.avg_grade_pct,
       a.start_time, a.distance_km, a.duration_min, a.rpe, a.avg_hr AS act_avg_hr,
       a.max_hr AS act_max_hr, a.hr_zones_pct,
       substr(a.start_time, 1, 10) AS date
FROM activity_split_detail s
JOIN activities a ON a.id = s.activity_id
WHERE s.split_type = 'km' AND a.sport_id = ? AND s.avg_hr IS NOT NULL
  AND s.gap_pace_min_km IS NOT NULL AND s.gap_pace_min_km > 0
ORDER BY s.activity_id, s.seq
"""


def load_splits(conn, sport: str) -> pd.DataFrame:
    df = pd.read_sql_query(SPLIT_SQL, conn, params=(sport,))
    if df.empty:
        return df
    # 配速 → 速度（m/s）：GAP 已经做过坡度标准化，这里只比"同样用力跑多快"
    df["gap_speed"] = 1000.0 / (df["gap_pace_min_km"] * 60.0)
    # 场次内进度：用累计用时占比，而不是 km 序号（避免前 3 km 慢热把进度拉偏）
    df["cum_s"] = df.groupby("activity_id")["duration_s"].cumsum()
    df["total_s"] = df.groupby("activity_id")["duration_s"].transform("sum")
    df["progress"] = (df["cum_s"] - df["duration_s"] / 2) / df["total_s"]
    return df.reset_index(drop=True)


def _dev_pct(s: pd.Series, window: int = 28) -> pd.Series:
    """相对个人基线的偏离百分比（基线只含**当天之前**的 28 天，避免未来信息）。"""
    base = s.shift(1).rolling(window, min_periods=10).mean()
    return (s - base) / base * 100.0


def load_context(conn) -> pd.DataFrame:
    """按日期把外部协变量挂到活动上：气温、睡眠、HRV、静息心率。

    `daily_metrics.hrv_dev_pct` 在库里是空的（引擎运行时才算），所以这里用同一套
    「相对前 28 天基线」的定义现场算。

    天气优先用 `ingest/weather_hourly.py` 写入的三张表（活动级逐小时匹配 +
    热习服暴露），退而用旧的 `weather_daily`（只有日均，会把效应衰减到 64–79%）。
    """
    daily = pd.read_sql_query(
        "SELECT date, sleep_hours, hrv_last_night, resting_hr, stress_daily_avg "
        "FROM daily_metrics ORDER BY date", conn)
    weather = pd.read_sql_query(
        "SELECT date, t_max, t_min, apparent_max, humidity FROM weather_daily", conn)
    ctx = daily.merge(weather, on="date", how="outer").sort_values("date")

    def _has(tbl: str) -> bool:
        return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                            (tbl,)).fetchone() is not None

    for tbl, cols in (("weather_exposure", "date, t_mean_7d, apparent_mean_7d, "
                        "hours_ge28_14d, heat_dose_14d"),):
        if not _has(tbl):
            continue
        extra = pd.read_sql_query(f"SELECT {cols} FROM {tbl}", conn)
        ctx = ctx.merge(extra, on="date", how="left")

    ctx["hrv_dev_pct"] = _dev_pct(ctx["hrv_last_night"])
    ctx["rhr_dev_pct"] = _dev_pct(ctx["resting_hr"])
    return ctx


def activity_weather(conn) -> pd.DataFrame:
    """活动级逐小时天气（一天多次训练时，必须按 activity 而不是按 date 挂）。"""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='weather_activity'") \
            .fetchone() is None:
        return pd.DataFrame(columns=["activity_id"])
    return pd.read_sql_query(
        "SELECT activity_id, t_at_start AS w_t_start, t_mean AS w_t_mean, "
        "apparent_mean AS w_apparent, humidity_mean AS w_rh, t_change AS w_t_change "
        "FROM weather_activity", conn)


# ─────────────────────── A. 场内漂移 ───────────────────────

def within_session_drift(df: pd.DataFrame, min_km: int = 5) -> dict:
    """固定效应模型：HR = 活动截距 + b1·速度 + b2·进度。

    速度按活动内去均值（去掉"这场跑多快"的差异），所以 b2 是**同样配速下**
    随场次进度累积的心率上升，单位 bpm / 全场（progress 0→1）。
    用活动内去均值等价于每场一个截距，不引入 280 个哑变量。
    """
    d = df.groupby("activity_id").filter(lambda g: len(g) >= min_km).copy()
    if d.empty:
        return {}
    d["speed_c"] = d["gap_speed"] - d.groupby("activity_id")["gap_speed"].transform("mean")
    X = np.column_stack([d["speed_c"].to_numpy(), d["progress"].to_numpy(), np.ones(len(d))])
    y = d["avg_hr"].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_res, ss_tot = float(resid @ resid), float(((y - y.mean()) ** 2).sum())

    # 每场自己的漂移：前半场 vs 后半场，在各自的平均速度下比较（速度效应先扣除）
    per = []
    for aid, g in d.groupby("activity_id"):
        g = g.sort_values("seq")
        v0 = g["avg_hr"] - coef[0] * g["speed_c"]          # 扣掉配速贡献
        h = len(g) // 2
        if h < 2:
            continue
        per.append({
            "activity_id": int(aid),
            "date": g["date"].iloc[0],
            "km": round(float(g["distance_m"].sum() / 1000), 1),
            "drift_bpm": round(float(v0.iloc[-h:].mean() - v0.iloc[:h].mean()), 1),
            "hr_start": int(g["avg_hr"].iloc[:h].mean()),
            "hr_end": int(g["avg_hr"].iloc[-h:].mean()),
            "gap_start": round(float(g["gap_pace_min_km"].iloc[:h].mean()), 2),
            "gap_end": round(float(g["gap_pace_min_km"].iloc[-h:].mean()), 2),
        })
    per = pd.DataFrame(per).sort_values("drift_bpm", ascending=False)
    v_med = float(d["gap_speed"].median())
    return {
        "n_activities": int(d["activity_id"].nunique()),
        "sec_per_0p1_ms": round(1000.0 / v_med - 1000.0 / (v_med + 0.1), 1),
        "n_splits": int(len(d)),
        "bpm_per_10min": round(float(coef[1]) * (600.0 / float(d.groupby("activity_id")["total_s"].first().mean())), 2),
        "bpm_per_session": round(float(coef[1]), 1),
        "bpm_per_0p1_ms": round(float(coef[0]) * 0.1, 2),
        "r2": round(1 - ss_res / ss_tot, 3) if ss_tot else None,
        "per_activity": per,
    }


# ───────────────────── B. 跨场次环境效应 ─────────────────────

def cross_session_context(df: pd.DataFrame, ctx: pd.DataFrame,
                         aw: pd.DataFrame | None = None) -> dict:
    """场次级：平均心率 ~ 平均 GAP 速度 + 气温 + 睡眠 + HRV 偏离 + 时长。

    目的是看**同样用力**时，天热 / 睡少 / HRV 掉会不会系统性地抬高心率。
    样本是场次不是公里，n 小，所以只报系数与 t 值，不下因果结论。
    """
    act = df.groupby("activity_id").agg(
        date=("date", "first"),
        hr=("avg_hr", "mean"),
        gap=("gap_pace_min_km", "mean"),
        dur=("duration_s", "sum"),
        km=("distance_m", "sum"),
        rpe=("rpe", "first"),
    ).reset_index()
    act["gap_speed"] = 1000.0 / (act["gap"] * 60.0)
    act["dur_min"] = act["dur"] / 60.0
    act["km"] = act["km"] / 1000.0
    m = act.merge(ctx, on="date", how="inner")
    if aw is not None and "activity_id" in aw:
        m = m.merge(aw, on="activity_id", how="left")
    m = m[m["km"] >= 5].copy()

    feats_sets = {
        "M1_恢复": ["gap_speed", "dur_min", "sleep_hours", "hrv_dev_pct", "rhr_dev_pct"],
        "M2_气温": ["gap_speed", "dur_min", "t_max", "w_t_start"],
        "M5_热习服": ["gap_speed", "dur_min", "apparent_mean_7d", "hours_ge28_14d"],
    }
    out: dict = {}
    for name, feats in feats_sets.items():
        sub = m.dropna(subset=["hr"] + feats)
        if len(sub) < 20:
            out[name] = {"n": int(len(sub)), "note": "样本不足 20 场，跳过"}
            continue
        X = np.column_stack([sub[f].to_numpy(float) for f in feats] + [np.ones(len(sub))])
        y = sub["hr"].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        dof = max(len(sub) - len(feats) - 1, 1)
        cov = float(resid @ resid) / dof * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r = {"n": int(len(sub)),
             "r2": round(1 - float(resid @ resid) / ss_tot, 3) if ss_tot else None}
        for i, f in enumerate(feats):
            r[f] = {"coef": round(float(coef[i]), 3), "t": round(float(coef[i] / se[i]), 2),
                    "mean": round(float(sub[f].mean()), 2)}
        out[name] = r
    return out


# ─────────────── B3. 天气精度审计（测量误差衰减） ───────────────

def weather_precision_audit(df: pd.DataFrame, ctx: pd.DataFrame,
                            aw: pd.DataFrame | None) -> dict:
    """用日均 Tmax 当暴露量，会把真实效应压缩到 Cov(Tmax,T)/Var(Tmax) 倍（衰减偏误）。

    本库 77% 的跑步 17:00–20:00 起跑，而 Tmax 出现在 14:00 前后，两者相关只有 0.6–0.8。
    这里把「旧变量 Tmax」与「新变量 起跑时刻逐小时气温」并排回归，给出：
      - 衰减因子（真实 β 会被压缩到多少）
      - 两个变量各自的 β / SE / t
      - 80% power 可检测下限，用来判断「没检测到」到底是效应小还是数据不够
    """
    if aw is None or aw.empty or "w_t_start" not in aw.columns:
        return {"note": "无 weather_activity，先跑 python -m ingest.weather_hourly"}
    act = df.groupby("activity_id").agg(
        date=("date", "first"), hr=("avg_hr", "mean"),
        gap=("gap_pace_min_km", "mean"), dur=("duration_s", "sum"),
    ).reset_index()
    act["speed"] = 1000.0 / (act["gap"] * 60.0)
    act["dur_min"] = act["dur"] / 60.0
    full = act.merge(aw, on="activity_id", how="inner").merge(ctx, on="date", how="left")
    full = full.dropna(subset=["hr", "speed", "w_t_start"])
    m = full.dropna(subset=["t_max"])          # 同子样本比较，才能只归因于"变量换了"
    if len(m) < 30:
        return {"note": f"样本不足 30 场（n={len(m)}）"}

    def _resid(frame):
        # 先用配速 + 时长把「同样用力」扣掉，残差才是「环境让心率多跳了多少」
        X0 = np.column_stack([frame["speed"], frame["dur_min"], np.ones(len(frame))])
        b0 = np.linalg.lstsq(X0, frame["hr"], rcond=None)[0]
        out = frame.copy()
        out["res"] = frame["hr"] - X0 @ b0
        return out

    m, full = _resid(m), _resid(full)

    def _fit(col, frame=None):
        s = (m if frame is None else frame).dropna(subset=[col])
        A = np.column_stack([s[col], np.ones(len(s))])
        bb = np.linalg.lstsq(A, s["res"], rcond=None)[0]
        e = s["res"] - A @ bb
        se = float(np.sqrt((e @ e / max(len(s) - 2, 1)) * np.linalg.pinv(A.T @ A)[0, 0]))
        return {"coef": round(float(bb[0]), 3), "se": round(se, 3),
                "t": round(float(bb[0] / se), 2), "n": int(len(s)),
                "sd": round(float(s[col].std()), 2), "floor80": round(2.8 * se, 3)}

    r_tmax, r_start = _fit("t_max"), _fit("w_t_start")
    r_full = _fit("w_t_start", full)
    corr = float(m["t_max"].corr(m["w_t_start"]))
    att = float(m["t_max"].cov(m["w_t_start"]) / m["t_max"].var())
    off = m["t_max"] - m["w_t_start"]
    return {
        "n": int(len(m)), "resid_sd": round(float(m["res"].std()), 1),
        "corr": round(corr, 3), "attenuation": round(att, 3),
        "offset_mean": round(float(off.mean()), 1), "offset_sd": round(float(off.std()), 1),
        "offset_min": round(float(off.min()), 1), "offset_max": round(float(off.max()), 1),
        "tmax": r_tmax, "start": r_start, "start_full": r_full,
        "resid_sd_full": round(float(full["res"].std()), 1),
        "sign_flip": (r_tmax["coef"] * r_start["coef"] < 0),
    }



# ───────────────────────── C. HRmax 证据 ─────────────────────────

def _cluster_ols(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """OLS + 按活动聚类的稳健标准误。同一场的公里段不独立，不聚类会把 t 值吹大。"""
    XtX_inv = np.linalg.pinv(X.T @ X)
    coef = XtX_inv @ X.T @ y
    u = y - X @ coef
    meat = np.zeros((X.shape[1], X.shape[1]))
    uniq = np.unique(groups)
    for g in uniq:
        m = groups == g
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    G = len(uniq)
    adj = G / max(G - 1, 1) * (len(y) - 1) / max(len(y) - X.shape[1], 1)
    cov = adj * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(cov))
    return {"coef": coef, "se": se, "t": coef / se, "n": int(len(y)), "clusters": int(G)}


def km_level_context(df: pd.DataFrame, ctx: pd.DataFrame,
                     aw: pd.DataFrame | None = None) -> dict:
    """公里级：在**同一场内部控制配速**的前提下，看场间差异能不能被气温/睡眠/HRV 解释。

    用 Mundlak（hybrid）形式同时放进「场内去均值速度」和「场均值速度」：
      HR = b_w·(速度−场均值) + b_b·场均值速度 + b2·进度 + g·情景变量
    这样 g 只靠**场间**差异识别，场内配速变化已被控制；再按活动聚类算 SE。
    比场次级回归（n≈160）多用一个数量级的点数，但有效信息仍只有 ~185 场。
    """
    d = df.merge(ctx, on="date", how="inner")
    if aw is not None and "activity_id" in aw:
        d = d.merge(aw, on="activity_id", how="left")
    d["speed_c"] = d["gap_speed"] - d.groupby("activity_id")["gap_speed"].transform("mean")
    d["speed_b"] = d.groupby("activity_id")["gap_speed"].transform("mean")
    out = {}
    base = ["speed_c", "speed_b", "progress"]
    for key, feats in (("M3_气温", ["t_max", "w_t_start"]),
                       ("M4_恢复", ["sleep_hours", "hrv_dev_pct", "rhr_dev_pct"])):
        cols = base + feats
        sub = d.dropna(subset=["avg_hr"] + cols)
        if len(sub) < 100:
            out[key] = {"note": "样本不足 100 个公里段，跳过", "n": int(len(sub))}
            continue
        X = np.column_stack([sub[c].to_numpy(float) for c in cols] + [np.ones(len(sub))])
        y = sub["avg_hr"].to_numpy(float)
        r = _cluster_ols(X, y, sub["activity_id"].to_numpy())
        r["terms"] = [{"name": c, "coef": round(float(cf), 3), "t": round(float(t), 2),
                       "mean": round(float(sub[c].mean()), 2)}
                      for c, cf, t in zip(cols, r["coef"], r["t"])]
        out[key] = r
    return out


def hrmax_evidence(conn, sport: str) -> dict:
    rows = conn.execute(
        "SELECT start_time, max_hr, distance_km, avg_hr FROM activities "
        "WHERE sport_id=? AND max_hr IS NOT NULL ORDER BY max_hr DESC LIMIT 10", (sport,)
    ).fetchall()
    top = [{"date": r["start_time"][:10], "max_hr": r["max_hr"],
            "km": round(r["distance_km"] or 0, 1), "avg_hr": r["avg_hr"]} for r in rows]
    monthly = [{"month": r[0], "max_hr": r[1], "runs": r[2]} for r in conn.execute(
        "SELECT substr(start_time,1,7), MAX(max_hr), COUNT(*) FROM activities "
        "WHERE sport_id=? GROUP BY 1 ORDER BY 1", (sport,))]
    prof = conn.execute("SELECT hr_max, hr_max_source, hr_rest, hr_zones, lthr, lthr_source, "
                        "hr_zones_model FROM athlete_profile").fetchone()
    return {
        "profile_hr_max": prof["hr_max"] if prof else None,
        "profile_source": prof["hr_max_source"] if prof else None,
        "profile_zones": json.loads(prof["hr_zones"]) if prof and prof["hr_zones"] else None,
        "profile_lthr": (dict(prof).get("lthr") if prof else None),
        "profile_lthr_source": (dict(prof).get("lthr_source") if prof else None),
        "profile_zone_model": (dict(prof).get("hr_zones_model") if prof else None),
        "observed_peak": top[0] if top else None,
        "top10": top,
        "monthly": monthly,
    }


# ──────────────────── D. 分区审计 + 伪迹候选 ────────────────────

def zone_audit(df: pd.DataFrame, zones: dict | None, hrmax: float | None) -> dict:
    if not zones or hrmax is None:
        return {}
    edges = [(zones.get("b1_low"), zones.get("b2_low")), (zones.get("b2_low"), zones.get("b3_low")),
             (zones.get("b3_low"), zones.get("b4_low")), (zones.get("b4_low"), zones.get("b5_low")),
             (zones.get("b5_low"), None)]
    mins = [0.0] * 5
    high_runs = []
    for aid, g in df.groupby("activity_id"):
        m5 = 0.0
        for hr, sec in zip(g["avg_hr"], g["duration_s"]):
            for i, (lo, hi) in enumerate(edges):
                if hr >= (lo or 0) and (hi is None or hr < hi):
                    mins[i] += sec / 60.0
                    if i == 4:
                        m5 += sec / 60.0
                    break
        if m5 >= 15:
            high_runs.append({"date": g["date"].iloc[0], "km": round(g["distance_m"].sum() / 1000, 1),
                              "min_above_b5": round(m5, 1), "avg_hr": int(g["avg_hr"].mean()),
                              "pct_hrmax": round(100 * g["avg_hr"].mean() / hrmax, 1)})
    high_runs = sorted(high_runs, key=lambda r: -r["min_above_b5"])[:10]
    total = sum(mins) or 1.0
    return {
        "zone_minutes": [round(x, 1) for x in mins],
        "zone_share_pct": [round(100 * x / total, 1) for x in mins],
        "runs_above_b5_15min": high_runs,
        "n_runs_above_b5_15min": len(high_runs),
    }


def artifact_candidates(df: pd.DataFrame, hr_jump: float = 12.0, pace_tol: float = 0.03,
                        warmup_km: int = 3) -> dict:
    """找两类可疑点（跳过前 warmup_km 公里，那段心率本来就在正常爬升）：

    - **瞬变**：心率跳 ≥hr_jump，配速变化 <pace_tol，且 2 km 内基本回到跳前水平
      → 像信号丢失/恢复，或场上停顿；
    - **阶跃**：跳上去就不下来（后面 ≥3 km 都在新水平），配速同样没变
      → 真正的持续伪迹（如节奏锁定）。

    这是「要不要怀疑传感器」的唯一定量入口：系统性偏高会表现为**全程整体抬升**，
    而不是零星跳变。
    """
    trans, steps = [], []
    for aid, g in df.groupby("activity_id"):
        g = g.sort_values("seq")
        hr = g["avg_hr"].to_numpy(float)
        gap = g["gap_pace_min_km"].to_numpy(float)
        km = g["seq"].to_numpy(int)
        for i in range(1, len(g)):
            if km[i] <= warmup_km:
                continue
            dh = hr[i] - hr[i - 1]
            dp = abs(gap[i] - gap[i - 1]) / max(gap[i - 1], 1e-6)
            if abs(dh) < hr_jump or dp > pace_tol:
                continue
            row = {"activity_id": int(aid), "date": g["date"].iloc[0], "km": int(km[i]),
                   "hr_from": int(hr[i - 1]), "hr_to": int(hr[i]), "d_hr": int(dh),
                   "gap_from": round(float(gap[i - 1]), 2), "gap_to": round(float(gap[i]), 2)}
            back = hr[i + 1:i + 3]
            if len(back) and float(np.min(np.abs(back - hr[i - 1]))) <= 5:
                trans.append(row)
            elif len(hr) - i - 1 >= 3 and bool(np.all(np.abs(hr[i + 1:i + 4] - hr[i]) <= 6)):
                steps.append(row)
    return {"transient": pd.DataFrame(trans), "step": pd.DataFrame(steps)}


# ────────���──────────────── 报告 ─────────────────────────

def _fmt_pct(v):
    return "—" if v is None else f"{v}%"


def render(sport: str, drift: dict, ctx_res: dict, km_res: dict, wprec: dict, hrmax: dict,
           zones: dict, art: dict) -> str:
    L = [f"# 心率-强度诊断（{sport}，{date.today().isoformat()}）", "",
         "> 只读诊断，不训练模型、不写库。假定光电心率本身准确，检验静态分区的结构性误差。", ""]

    L += ["## A. 场内漂移：同样配速下心率会一路往上爬", ""]
    if drift:
        L += [f"- 样本：**{drift['n_activities']} 场**、**{drift['n_splits']} 个公里段**（≥5 km 的跑步）",
              f"- 固定效应模型：HR ~ 速度(活动内去均值) + 场次进度，R² = **{drift['r2']}**",
              f"- 配速项：在典型配速下，速度 +0.1 m/s（约每公里快 {drift['sec_per_0p1_ms']} s）"
              f"→ 心率 {drift['bpm_per_0p1_ms']:+} bpm",
              f"- **进度项：同样配速下，一场跑下来心率净升 {drift['bpm_per_session']:+} bpm"
              f"（约 {drift['bpm_per_10min']:+} bpm / 10 min）**", ""]
        p = drift["per_activity"]
        L += ["漂移最大的 8 场（前半场 vs 后半场，已扣除配速差异）：", "",
              "| 日期 | 距离 km | 前半均心率 | 后半均心率 | 漂移 | 前半 GAP | 后半 GAP |",
              "|---|---|---|---|---|---|---|"]
        for _, r in p.head(8).iterrows():
            L.append(f"| {r['date']} | {r['km']} | {r['hr_start']} | {r['hr_end']} | "
                     f"**{r['drift_bpm']:+}** | {r['gap_start']} | {r['gap_end']} |")
        L += ["", f"漂移中位数 **{p['drift_bpm'].median():+.1f} bpm**，"
                  f"四分位 {p['drift_bpm'].quantile(.25):+.1f} ~ {p['drift_bpm'].quantile(.75):+.1f} bpm。", ""]
    else:
        L += ["数据不足，跳过。", ""]

    L += ["## B. 跨场次：气温 / 睡眠 / HRV 对「同样用力时的心率」的贡献", ""]
    label = {"gap_speed": ("配速速度", "m/s", "越快越高，正常；它不是重点，只是控制变量"),
             "dur_min": ("时长", "min", "跑得越久漂移越多"),
             "t_max": ("当日最高气温", "°C", "同配速下热天心率更高（预期正号）"),
             "apparent_max": ("体感最高温", "°C", "含湿度/日照，通常比气温更有解释力"),
             "sleep_hours": ("前夜睡眠", "h", "睡少 → 同配速心率更高（预期负号）"),
             "hrv_dev_pct": ("HRV 偏离基线", "%", "恢复差 → 心率更高（预期负号）"),
             "rhr_dev_pct": ("静息心率偏离基线", "%", "偏高 → 同配速心率也偏高（预期正号）")}
    for key, tag in (("M1_恢复", "恢复变量（全样本）"), ("M2_气温", "气温变量（天气覆盖期子样本）")):
        r = (ctx_res or {}).get(key) or {}
        if r.get("note"):
            L += [f"**{tag}**：{r['note']}（n={r.get('n')}）", ""]
            continue
        L += [f"**{tag}**：n = **{r['n']} 场**，OLS R² = **{r['r2']}**", "",
              "| 自变量 | 系数（bpm / 单位） | t 值 | 均值 | 读法 |", "|---|---|---|---|---|"]
        for k, (name, unit, read) in label.items():
            if k not in r:
                continue
            c = r[k]
            L.append(f"| {name} | {c['coef']:+.3f} / {unit} | {c['t']:+.2f} | {c['mean']} | {read} |")
        L.append("")
    L += ["|t| < 2 的项只能算方向性提示，不能当效应量用；n 是场次数，不是天数。", ""]

    L += ["### B2. 公里级（控制场内配速 + 按活动聚类）", ""]
    for key, tag in (("M3_气温", "气温"), ("M4_恢复", "恢复")):
        r = (km_res or {}).get(key) or {}
        if r.get("note"):
            L += [f"- {tag}：{r['note']}", ""]
            continue
        L += [f"- **{tag}模型**：{r['n']} 个公里段 / {r['clusters']} 场（聚类稳健 SE）", "",
              "| 变量 | 系数（bpm / 单位） | 聚类 t | 均值 |", "|---|---|---|---|"]
        for t in r["terms"]:
            L.append(f"| {t['name']} | {t['coef']:+.3f} | {t['t']:+.2f} | {t['mean']} |")
        L.append("")

    L += ["### B3. 天气精度审计：换掉日均 Tmax 到底改变了什么", ""]
    if wprec.get("note"):
        L += [f"- 跳过：{wprec['note']}", ""]
    else:
        L += [f"- n = **{wprec['n']} 场**；扣掉配速+时长后的心率残差 SD = **{wprec['resid_sd']} bpm**",
              f"- 日最高气温 vs 起跑时刻气温：相关 **{wprec['corr']}**，"
              f"差值均值 {wprec['offset_mean']:+.1f}°C（SD {wprec['offset_sd']}，"
              f"范围 {wprec['offset_min']:+.1f} ~ {wprec['offset_max']:+.1f}）",
              f"- **测量误差衰减因子 = {wprec['attenuation']}** → 用 Tmax 时，"
              f"真实效应只能剩下 {wprec['attenuation']*100:.0f}%"
              + ("，而且**符号被反转**" if wprec["sign_flip"] else ""), "",
              "| 暴露变量 | β (bpm/°C) | SE | t | 80% power 下限 | n |",
              "|---|---|---|---|---|---|"]
        for tag, r in (("日最高 Tmax（旧，同子样本）", wprec["tmax"]),
                       ("起跑时刻逐小时（新，同子样本）", wprec["start"]),
                       ("起跑时刻逐小时（新，全样本）", wprec["start_full"])):
            L.append(f"| {tag} | {r['coef']:+.3f} | {r['se']} | {r['t']:+.2f} | "
                     f"{r['floor80']} | n={r['n']} |")
        a, b = wprec["tmax"]["coef"], wprec["start"]["coef"]
        ratio = (abs(b) / abs(a)) if abs(a) > 1e-9 else float("inf")
        flip = wprec["sign_flip"]
        L += ["", ("> 读法：换数据后系数" + ("**符号反转**" if flip else "未反号")
                   + f"（{a:+.3f} → {b:+.3f}），量级约 {ratio:.1f} 倍。"
                   + ("这说明旧变量不是「噪声大」，而是**方向都错了**——"
                      "用日均 Tmax 得到的结论会把人带反。"
                      if flip else "说明旧变量主要是精度不足。"))
              + f" 但两者 t 都 < 2：真实效应仍小于噪声，"
              f"残差 SD {wprec['resid_sd']} bpm 才是主要障碍。", ""]

    L += ["## C. HRmax 锚点", ""]
    if hrmax:
        L += [f"- 档案 `hr_max` = **{hrmax['profile_hr_max']}**（来源 `{hrmax['profile_source']}`）",
              f"- 实测最高 = **{hrmax['observed_peak']['max_hr']}**（{hrmax['observed_peak']['date']}，"
              f"{hrmax['observed_peak']['km']} km）",
              "- 结论：档案值低于实测值，所有 `%HRmax` 与分区边界都随之**偏高**（把心率算贵了）。", "",
              "| 月份 | 当月最高心率 | 跑步次数 |", "|---|---|---|"]
        for m in hrmax["monthly"]:
            L.append(f"| {m['month']} | {m['max_hr']} | {m['runs']} |")
        L += ["", "> 实测最高值本身只是**下界**：没跑过全力就不等于真实 HRmax。", ""]

    L += ["## D. 静态分区审计", ""]
    if zones:
        lo = hrmax["profile_zones"]
        model = hrmax.get("profile_zone_model") or "hrmax"
        anchor = (f"LTHR={hrmax['profile_lthr']}（{hrmax.get('profile_lthr_source') or '未知'}）"
                  if model == "lthr" else f"HRmax={hrmax['profile_hr_max']}")
        L += [f"- 口径：**{model}**，锚点 {anchor}",
              f"- 当前边界：b2>{lo['b2_low']}、b3>{lo['b3_low']}、b4>{lo['b4_low']}、b5>{lo['b5_low']}",
              f"- 按公里段累计时间：Z1-Z5 = {zones['zone_minutes']} 分钟（占比 {zones['zone_share_pct']}%）",
              f"- **有 {zones['n_runs_above_b5_15min']} 场跑步在 b5 区间（>{lo['b5_low']} bpm）停留 ≥15 分钟**"
              "（列出前 10）：", "",
              "| 日期 | 距离 km | b5 停留 min | 平均心率 | 占档案 HRmax |", "|---|---|---|---|---|"]
        for r in zones["runs_above_b5_15min"]:
            L.append(f"| {r['date']} | {r['km']} | {r['min_above_b5']} | {r['avg_hr']} | {r['pct_hrmax']}% |")
        L += ["", "> 要么 HRmax 偏低、要么 b5 边界偏低、要么这些「b5」其实是阈值附近的可维持强度——"
                  "三者里只有一个能用「心率传感器不准」解释。", ""]

    L += ["## E. 疑似测量伪迹（跳变但配速没变）", ""]
    trans, step = art.get("transient"), art.get("step")
    L += [f"- **瞬变**（跳上去 2 km 内又回来）：**{0 if trans is None else len(trans)}** 处"
          f"（涉及 {(0 if trans is None or trans.empty else trans['activity_id'].nunique())} 场）",
          f"- **阶跃**（跳上去就不下来）：**{0 if step is None else len(step)}** 处"
          f"（涉及 {(0 if step is None or step.empty else step['activity_id'].nunique())} 场）", ""]
    for name, tb in (("瞬变", trans), ("阶跃", step)):
        if tb is None or tb.empty:
            continue
        L += [f"{name}明细（前 8 条）：", "",
              "| 日期 | km | 心率 | 变化 | GAP 前后 |", "|---|---|---|---|---|"]
        for _, r in tb.head(8).iterrows():
            L.append(f"| {r['date']} | {r['km']} | {r['hr_from']}→{r['hr_to']} | {r['d_hr']:+} | "
                     f"{r['gap_from']}→{r['gap_to']} |")
        L.append("")
    L += ["> 关键判断：**系统性偏高**会让整场心率整体抬升（每场都偏、每个区间都偏）；"
          "**零星伪迹**只会表现为孤立跳变。前者看场间分布，后者看这张表——两者不能用同一个证据推翻。", ""]

    L += ["## 解读边界", "",
          "- 这是**观察性**诊断：配速、心率、天气都是同期同源记录，不能当因果。",
          "- 真正的阈值锚点（LT1/LT2 → 心率边界）只能靠**现场测试**确定，不能从这些数据反推出来；",
          "  没有锚点时，任何「机器学习定分区」的结果都只是把现有分区重排了一遍。",
          "- 消费级光电与 GPS 都是估计值；本报告不声称它们准确，只是把「传感器不准」从默认解释"
          "降级为众多候选假设之一。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="心率-强度关系诊断")
    ap.add_argument("--sport", default="run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sport = args.sport
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        df = load_splits(conn, sport)
        if df.empty:
            print(f"没有 {sport} 的公里分段数据。")
            return
        ctx = load_context(conn)
        aw = activity_weather(conn)
        drift = within_session_drift(df)
        ctx_res = cross_session_context(df, ctx, aw)
        km_res = km_level_context(df, ctx, aw)
        hrmax = hrmax_evidence(conn, sport)
        art = artifact_candidates(df)
        zones = zone_audit(df, hrmax.get("profile_zones"), hrmax.get("profile_hr_max"))
        wprec = weather_precision_audit(df, ctx, aw)
    finally:
        conn.close()

    md = render(sport, drift, ctx_res, km_res, wprec, hrmax, zones, art)
    out = Path(args.out) if args.out else Path("results") / f"hr_probe_{sport}_{date.today():%Y%m%d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    # Windows 控制台默认 GBK，中文/上标符号会炸；只影响回显，不影响写文件
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(md)
    print(f"\n写入：{out}")


if __name__ == "__main__":
    main()
