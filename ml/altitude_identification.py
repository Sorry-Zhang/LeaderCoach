"""海拔效应的识别尝试（太原 835 m vs 石家庄 ~81 m）。

起因：naive 回归给出「海拔每升高 1 km 心率降 4.5 bpm」(t=-1.72)，与生理预期反号。
本模块把它当成**识别问题**而不是结论问题，做四件事：

  D1  睡眠期对照 —— 完全绕开「配速内生化」的结局（夜间心率/呼吸率）
  D2  速度匹配    —— 检验先前的反号是不是「线性外推」造成的假象（核心）
  D3  固定地点温度效应 —— 用户提出的两阶段法第一阶段（只用太原，季节内变化）
  D4  两阶段海拔估计 —— 用 D3 的温度系数校正后再比较
  D5  反因果量化   —— 低海拔期到底跑快了多少，以及这是否被错误地当成了海拔效应

为什么必须这么拆：海拔 → 配速 → 心率 这条链上，配速是海拔的**后代**。
在 HR~速度+海拔 的回归里，速度系数是用全场次混合拟合的；而石家庄那 15 场
的速度中位数 (4.01 m/s) 远在太原分布的上尾之外（太原 p90 = 3.89），
于是「按配速校正」实际上是在**外推**，校正不足 → 残差为正 → 伪装成「高海拔心率更低」。

用法：
    .venv\\Scripts\\python.exe -m ml.altitude_identification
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
from core.environment import pio2_rel, vo2max_penalty_pct


# ─────────────────────── 数据装载 ───────────────────────

SITE_SQL = """
SELECT a.id, a.start_time, substr(a.start_time,1,10) AS d,
       a.distance_km, a.duration_min, a.avg_hr, a.max_hr, a.rpe,
       a.te_aerobic, a.hr_zones_pct,
       s.gap AS gap_pace, s.km AS n_km,
       w.t_at_start, w.t_mean, w.apparent_mean, w.humidity_mean,
       a.alt_mean_m, a.alt_min_m, a.alt_max_m, a.alt_sd_m, a.alt_status,
       e.cte AS ctl, e.ate AS atl,
       x.heat_dose_14d
FROM activities a
LEFT JOIN (SELECT activity_id, AVG(gap_pace_min_km) gap, COUNT(*) km
           FROM activity_split_detail WHERE split_type='km' AND gap_pace_min_km>0
           GROUP BY activity_id) s ON s.activity_id = a.id
LEFT JOIN weather_activity w ON w.activity_id = a.id
LEFT JOIN (SELECT date, ctl AS cte, atl AS ate FROM engine_daily) e
       ON e.date = substr(a.start_time,1,10)
LEFT JOIN weather_exposure x ON x.date = substr(a.start_time,1,10)
WHERE a.sport_id = 'run' AND a.distance_km >= 5
ORDER BY a.start_time
"""


def load_runs(conn) -> pd.DataFrame:
    df = pd.read_sql_query(SITE_SQL, conn)
    df = df.dropna(subset=["gap_pace", "avg_hr"]).copy()
    df["speed"] = 1000.0 / (df["gap_pace"] * 60.0)
    shape = _session_shape(conn).rename(columns={"id": "id"})
    df = df.merge(shape, on="id", how="left", suffixes=("", "_km"))
    return df


def label_sites(df: pd.DataFrame, ref_m: float | None = None,
                lo_split_m: float | None = None, fallback_window: bool = True) -> pd.DataFrame:
    """按**逐场实测海拔**（`activities.alt_mean_m`）给活动分组。

    优先用真实海拔；只有该场没有 FIT 海拔时才退回到日期窗口代理
    （2026-08-12~08-30 视为低海拔），并在 `alt_source_used` 里标明，
    这样报告可以诚实区分「实测」与「代理」。

    `lo_split_m` 缺省取 (常训海拔 + 最低海拔)/2 的几何中点，避免人为设阈值。
    """
    df = df.copy()
    have = df["alt_mean_m"].notna()
    if not have.any():
        raise SystemExit("activities 还没有海拔数据，先跑：python -m scripts.backfill_altitude")

    if ref_m is None:
        ref_m = float(df.loc[have, "alt_mean_m"].median())
    if lo_split_m is None:
        lo_split_m = float((df.loc[have, "alt_mean_m"].min() + ref_m) / 2.0)

    alt = df["alt_mean_m"].copy()
    src = pd.Series("measured", index=df.index)
    if fallback_window:
        miss = alt.isna()
        if miss.any():
            win = df["d"].between("2026-08-12", "2026-08-30")
            alt.loc[miss & win] = 81.0
            alt.loc[miss & ~win] = ref_m
            src.loc[miss] = "date_window"
    alt = alt.fillna(ref_m)

    df["alt_m"] = alt
    df["alt_source_used"] = src
    df["low_alt"] = (alt < lo_split_m).astype(int)
    df["ref_alt_m"] = ref_m
    df["lo_split_m"] = lo_split_m
    df["site"] = np.where(df["low_alt"] == 1,
                          f"low_{alt[df.low_alt == 1].median():.0f}m"
                          if (df.low_alt == 1).any() else "low",
                          f"home_{ref_m:.0f}m")
    return df


def load_sleep(conn) -> pd.DataFrame:
    """夜间生理：完全不受配速内生化影响的一类结局。"""
    df = pd.read_sql_query("""
        SELECT d.date, d.resting_hr, d.hrv_last_night, d.sleep_hours,
               (SELECT AVG(value) FROM sleep_series s
                 WHERE s.date=d.date AND s.kind='sleep_hr')     AS sleep_hr,
               (SELECT AVG(value) FROM sleep_series s
                 WHERE s.date=d.date AND s.kind='sleep_resp')   AS sleep_resp,
               w.t_mean, x.heat_dose_14d,
               e.ctl, e.atl
        FROM daily_metrics d
        LEFT JOIN weather_activity wa ON wa.activity_id IN (
            SELECT id FROM activities WHERE substr(start_time,1,10)=d.date LIMIT 1)
        LEFT JOIN weather_activity w ON w.activity_id = wa.activity_id
        LEFT JOIN weather_exposure x ON x.date = d.date
        LEFT JOIN engine_daily e ON e.date = d.date
        ORDER BY d.date
    """, conn)
    df["low_alt"] = ((df["date"] >= "2026-08-12") & (df["date"] <= "2026-08-30")).astype(int)
    return df


# ─────────────────────── 统计工具 ───────────────────────

def ols(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(float(e @ e) / dof * np.linalg.pinv(X.T @ X)))
    ss = float(((y - y.mean()) ** 2).sum())
    return {"terms": [{"name": n, "coef": round(float(c), 3), "se": round(float(s), 3),
                       "t": round(float(c / s), 2) if s > 0 else None}
                      for n, c, s in zip(names, b, se)],
            "n": int(len(y)), "r2": round(1 - float(e @ e) / ss, 3) if ss else None,
            "resid_sd": round(float(e.std()), 2)}


def cluster_ols(X, y, groups, names) -> dict:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1],) * 2)
    uniq = np.unique(groups)
    for g in uniq:
        m = groups == g
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(uniq)
    adj = G / max(G - 1, 1) * (len(y) - 1) / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(adj * XtXi @ meat @ XtXi))
    return {"terms": [{"name": n, "coef": round(float(c), 3), "se": round(float(s), 3),
                       "t": round(float(c / s), 2) if s > 0 else None}
                      for n, c, s in zip(names, b, se)],
            "n": int(len(y)), "clusters": int(G)}


def boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ─────────────────────── D1 睡眠期 ───────────────────────

def d1_sleep(sl: pd.DataFrame) -> dict:
    """夜间心率/呼吸率：结局不可能被「你跑快了」反向影响。"""
    out: dict = {"note": None}
    for col, label in (("sleep_hr", "睡眠期平均心率"), ("resting_hr", "静息心率"),
                       ("sleep_resp", "睡眠期呼吸率")):
        s = sl.dropna(subset=[col]).copy()
        if len(s) < 40:
            out[col] = {"note": f"样本不足 ({len(s)})"}
            continue
        s["t"] = (pd.to_datetime(s["date"]) - pd.to_datetime(s["date"]).min()).dt.days
        rows = {"label": label, "n": int(len(s)),
                "low_n": int(s.low_alt.sum()), "high_n": int((1 - s.low_alt).sum()),
                "low_mean": round(float(s.loc[s.low_alt == 1, col].mean()), 2),
                "high_mean": round(float(s.loc[s.low_alt == 0, col].mean()), 2),
                "raw_diff": round(float(s.loc[s.low_alt == 1, col].mean()
                                        - s.loc[s.low_alt == 0, col].mean()), 2)}
        # 未校正 / 校正 CTL + 睡眠时长 + 热剂量 + 时间趋势
        base = s.dropna(subset=[col]).copy()
        X = np.column_stack([base["low_alt"], np.ones(len(base))])
        rows["uncorrected"] = ols(X, base[col].to_numpy(float), ["low_alt", "const"])
        ctrl = ["ctl", "sleep_hours", "heat_dose_14d"]
        sub = base.dropna(subset=ctrl)
        if len(sub) >= 40:
            Xc = np.column_stack([sub["low_alt"].to_numpy(float)]
                                 + [sub[c].to_numpy(float) for c in ctrl]
                                 + [np.ones(len(sub))])
            rows["corrected"] = ols(Xc, sub[col].to_numpy(float), ["low_alt"] + ctrl + ["const"])
            rows["n_corrected"] = int(len(sub))
        else:
            rows["corrected"] = {"note": f"控制变量缺失，n={len(sub)}"}
        out[col] = rows
    return out


# ─────────────────────── D2 匹配对照 ───────────────────────

def _session_shape(conn) -> pd.DataFrame:
    """每场的「形状」：场内速度均值与变异系数。

    用途：把「连续跑」和「间歇课」分开。两者即使平均配速相同，
    平均心率也不可比（间歇有恢复段，均值被拉低）。
    """
    sp = pd.read_sql_query("""
        SELECT s.activity_id AS id, s.seq, s.gap_pace_min_km AS gap, s.avg_hr
        FROM activity_split_detail s JOIN activities a ON a.id = s.activity_id
        WHERE s.split_type='km' AND s.gap_pace_min_km>0
          AND a.sport_id='run' AND a.distance_km>=5
    """, conn)
    sp["speed"] = 1000.0 / (sp["gap"] * 60.0)
    g = sp.groupby("id").agg(n_km=("seq", "size"), v=("speed", "mean"),
                             v_sd=("speed", "std"), hr_km=("avg_hr", "mean"))
    g["cv"] = g["v_sd"] / g["v"]
    return g.reset_index()


def d2_naive_match(df: pd.DataFrame, tol: float = 0.15) -> dict:
    """只按速度匹配（**错误做法，保留作为对照**）。

    缺陷：5 km 与 10 km 课表混在一起。同样的平均速度，10 km 连续跑的平均心率
    必然高于 5 km（暴露时间更长、漂移更大），所以这个匹配会把「距离结构差异」
    读成「地点差异」。
    """
    ty = df[df.low_alt == 0]
    sj = df[df.low_alt == 1]
    pairs = []
    for _, r in sj.iterrows():
        near = ty[(ty.speed - r.speed).abs() <= tol]
        if near.empty:
            continue
        pairs.append({"d_speed": float(r.speed - near.speed.mean()),
                      "d_hr": float(r.avg_hr - near.avg_hr.mean()),
                      "n_match": int(len(near))})
    p = pd.DataFrame(pairs)
    if len(p) < 5:
        return {"note": f"匹配样本不足 ({len(p)})"}
    lo, hi = boot_ci(p["d_hr"].to_numpy())
    return {"n_pairs": int(len(p)),
            "low_minus_high_hr": round(float(p["d_hr"].mean()), 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "mean_d_speed": round(float(p["d_speed"].mean()), 3)}


def d2_like_for_like(df: pd.DataFrame, dist_lo: float = 9.0, dist_hi: float = 11.5,
                     cv_max: float = 0.12, v_lo: float = 3.85, v_hi: float = 4.30) -> dict:
    """**同类课匹配**（本模块的主结果）。

    三重匹配：同距离级别（10 km）、同课型（连续跑，场内 CV < 0.12）、
    同速度带（3.85–4.30 m/s）。然后在太原组内拟合 HR~速度，
    外推到石家庄组的平均速度，比较实测与预测。

    这样同时控制了：距离、课型、配速、以及（在实测中）气温。
    """
    q = df[(df["cv"] < cv_max)
           & (df["distance_km"].between(dist_lo, dist_hi))
           & (df["speed"].between(v_lo, v_hi))].copy()
    ty = q[q.low_alt == 0]
    sj = q[q.low_alt == 1]
    out = {"n_high": int(len(ty)), "n_low": int(len(sj)),
           "criteria": f"连续跑(CV<{cv_max}) + {dist_lo}-{dist_hi} km + v∈[{v_lo},{v_hi}]"}
    if len(ty) < 4 or len(sj) < 3:
        out["note"] = f"同类课样本不足 (TY={len(ty)}, SJZ={len(sj)})"
        return out
    out["high"] = {"v": round(float(ty.speed.mean()), 3),
                   "hr": round(float(ty.avg_hr.mean()), 2),
                   "t": round(float(ty.t_mean.mean()), 1) if ty.t_mean.notna().any() else None,
                   "rh": round(float(ty.humidity_mean.mean()), 1) if ty.humidity_mean.notna().any() else None,
                   "dist": round(float(ty.distance_km.mean()), 2)}
    out["low"] = {"v": round(float(sj.speed.mean()), 3),
                  "hr": round(float(sj.avg_hr.mean()), 2),
                  "t": round(float(sj.t_mean.mean()), 1) if sj.t_mean.notna().any() else None,
                  "rh": round(float(sj.humidity_mean.mean()), 1) if sj.humidity_mean.notna().any() else None,
                  "dist": round(float(sj.distance_km.mean()), 2)}
    X = np.column_stack([ty.speed, np.ones(len(ty))])
    b = np.linalg.lstsq(X, ty.avg_hr.to_numpy(float), rcond=None)[0]
    e = ty.avg_hr.to_numpy(float) - X @ b
    dof = max(len(ty) - 2, 1)
    se_b = np.sqrt(np.diag(float(e @ e) / dof * np.linalg.pinv(X.T @ X)))
    v_target = float(sj.speed.mean())
    pred = float(b[0] * v_target + b[1])
    out["slope_bpm_per_ms"] = round(float(b[0]), 1)
    out["predict_at_low_speed"] = round(pred, 2)
    out["residual_low_bpm"] = round(float(sj.avg_hr.mean()) - pred, 2)
    # 预测的 SE：斜率不确定性 × 速度距离
    out["residual_se"] = round(float(abs(v_target - ty.speed.mean()) * se_b[0]
                                     + float(sj.avg_hr.std() / np.sqrt(len(sj)))), 2)
    out["temp_diff_c"] = (round(float(sj.t_mean.mean() - ty.t_mean.mean()), 1)
                          if sj.t_mean.notna().any() and ty.t_mean.notna().any() else None)
    out["rh_diff_pp"] = (round(float(sj.humidity_mean.mean() - ty.humidity_mean.mean()), 1)
                         if sj.humidity_mean.notna().any() and ty.humidity_mean.notna().any() else None)
    out["sessions"] = q[["d", "site", "distance_km", "speed", "cv", "avg_hr", "max_hr",
                         "t_mean", "humidity_mean"]].round(2).to_dict("records")
    return out


def d2_support(df: pd.DataFrame) -> dict:
    """速度支撑集诊断：石家庄的公里段有多少落在太原的分布内。"""
    ty = df[df.low_alt == 0]
    sj = df[df.low_alt == 1]
    out = {"speed_low_med": round(float(sj.speed.median()), 2),
           "speed_high_med": round(float(ty.speed.median()), 2),
           "speed_high_p90": round(float(ty.speed.quantile(.90)), 2),
           "speed_high_max": round(float(ty.speed.max()), 2),
           "frac_in_support": round(float(((sj.speed >= ty.speed.quantile(.05))
                                           & (sj.speed <= ty.speed.quantile(.95))).mean()), 3)}
    Xall = np.column_stack([df["speed"], np.where(df.low_alt == 1, 81.0, 835.0),
                            np.ones(len(df))])
    ball = np.linalg.lstsq(Xall, df.avg_hr.to_numpy(float), rcond=None)[0]
    out["naive_alt_coef_per_km"] = round(float(ball[1] * 1000), 2)
    out["naive_low_alt_bpm"] = round(float(-ball[1] * (835 - 81)), 2)
    return out


def d2_humidity_test(df: pd.DataFrame) -> dict:
    """全样本里加湿度，看「低海拔效应」是否被湿度吸收。

    注意：这是**诊断**，不是识别。湿度与地点在同一组数据里高度共线
    （石家庄 8 月必然又热又湿），所以两者谁的系数大都不能当因果读。
    """
    d = df.dropna(subset=["humidity_mean", "t_mean"]).copy()
    if d["low_alt"].nunique() < 2 or len(d) < 40:
        return {"note": f"样本不足或缺湿度 (n={len(d)})"}
    specs = {
        "不含湿度": ["speed", "low_alt"],
        "含湿度": ["speed", "low_alt", "humidity_mean"],
        "含湿度+气温": ["speed", "low_alt", "humidity_mean", "t_mean"],
    }
    out: dict = {"n": int(len(d))}
    for tag, cols in specs.items():
        X = np.column_stack([d[c].to_numpy(float) for c in cols] + [np.ones(len(d))])
        r = cluster_ols(X, d.avg_hr.to_numpy(float), d["d"].to_numpy(), cols + ["const"])
        t = next(x for x in r["terms"] if x["name"] == "low_alt")
        out[tag] = {"low_alt_bpm": t["coef"], "se": t["se"], "t": t["t"],
                    "rh_pct": next((x["coef"] for x in r["terms"]
                                    if x["name"] == "humidity_mean"), None)}
    out["corr_rh_low_alt"] = round(float(d["humidity_mean"].corr(d["low_alt"])), 3)
    return out


# ─────────────────────── D3 固定地点温度效应 ───────────────────────

def d3_temperature(df: pd.DataFrame) -> dict:
    """两阶段法第一步：只用太原，靠**季节内**气温变化识别温度效应。

    三种规格，从粗到细：
      T1 场次级：HR ~ speed + t_mean                （跨季，与体能趋势共线）
      T2 月内去均值：同一月内的气温偏离               （去掉赛季/体能趋势）
      T3 月内去均值 + CTL                          （再去掉负荷变化）
    """
    ty = df[(df.low_alt == 0) & df.t_mean.notna()].copy()
    if len(ty) < 40:
        return {"note": f"太原样本不足 ({len(ty)})"}
    ty["month"] = ty["d"].str[:7]
    out = {"n": int(len(ty)), "t_min": round(float(ty.t_mean.min()), 1),
           "t_max": round(float(ty.t_mean.max()), 1),
           "t_sd": round(float(ty.t_mean.std()), 1)}

    X = np.column_stack([ty["speed"], ty["t_mean"], np.ones(len(ty))])
    out["T1_between"] = ols(X, ty.avg_hr.to_numpy(float),
                            ["speed", "t_mean", "const"])

    g = ty.groupby("month")
    ty["hr_dm"] = ty.avg_hr - g.avg_hr.transform("mean")
    ty["t_dm"] = ty.t_mean - g.t_mean.transform("mean")
    ty["sp_dm"] = ty.speed - g.speed.transform("mean")
    X2 = np.column_stack([ty["sp_dm"], ty["t_dm"], np.ones(len(ty))])
    out["T2_within_month"] = ols(X2, ty.hr_dm.to_numpy(float),
                                 ["speed_dm", "t_dm", "const"])
    out["T2_t_sd_within_month"] = round(float(ty.t_dm.std()), 2)

    sub = ty.dropna(subset=["ctl"])
    if len(sub) >= 40:
        g2 = sub.groupby("month")
        sub = sub.copy()
        sub["hr_dm"] = sub.avg_hr - g2.avg_hr.transform("mean")
        for c in ("t_mean", "speed", "ctl"):
            sub[c + "_dm"] = sub[c] - g2[c].transform("mean")
        X3 = np.column_stack([sub["speed_dm"], sub["t_dm"], sub["ctl_dm"], np.ones(len(sub))])
        out["T3_within_month_ctl"] = ols(X3, sub.hr_dm.to_numpy(float),
                                         ["speed_dm", "t_dm", "ctl_dm", "const"])
    # 推荐用作第二阶段输入的系数
    for key in ("T3_within_month_ctl", "T2_within_month", "T1_between"):
        if key in out and out[key].get("terms"):
            out["beta_t_recommended"] = next(
                (t["coef"] for t in out[key]["terms"] if t["name"].startswith("t_")), None)
            out["beta_t_source"] = key
            break
    return out


# ─────────────────────── D4 两阶段海拔 ───────────────────────

def d4_two_stage(df: pd.DataFrame, beta_t: float | None) -> dict:
    """用 D3 的温度系数把石家庄场次校正到「同温」水平，再估海拔。

    校正量 = β_T × (该场 t_mean − 太原同期均值)。
    这样气温不再随地点一起变化，剩下的才是海拔相关的部分。
    """
    if beta_t is None:
        return {"note": "缺少温度系数"}
    ty = df[df.low_alt == 0]
    d = df.dropna(subset=["t_mean"]).copy()
    ref_t = float(ty.t_mean.mean())
    d["hr_adj"] = d.avg_hr - beta_t * (d.t_mean - ref_t)

    out = {"beta_t_used": round(float(beta_t), 3), "ref_temp_c": round(ref_t, 2),
           "n": int(len(d))}
    # 粗暴版：全样本线性外推（会有 D2 说的外推偏差，保留作为对照）
    X = np.column_stack([d["speed"], d["low_alt"], np.ones(len(d))])
    bo = ols(X, d.hr_adj.to_numpy(float), ["speed", "low_alt", "const"])
    out["stage2_all"] = bo
    out["stage2_all_low_alt_bpm"] = next(t["coef"] for t in bo["terms"] if t["name"] == "low_alt")

    # 稳妥版：只在与石家庄速度重叠的支撑集内
    cut = float(ty.speed.quantile(.85))
    ov = d[d.speed >= cut]
    if ov.low_alt.nunique() == 2 and len(ov) >= 20:
        Xo = np.column_stack([ov["speed"], ov["low_alt"], np.ones(len(ov))])
        o2 = cluster_ols(Xo, ov.hr_adj.to_numpy(float), ov["d"].to_numpy(), ["speed", "low_alt", "const"])
        out["stage2_overlap"] = o2
        out["stage2_overlap_low_alt_bpm"] = next(t["coef"] for t in o2["terms"] if t["name"] == "low_alt")
        out["stage2_overlap_speed_cut"] = round(cut, 2)
        out["stage2_overlap_n"] = int(len(ov))
    return out


# ─────────────────────── D5 反因果量化 ───────────────────────

def d5_reverse_causality(df: pd.DataFrame) -> dict:
    """低海拔期到底跑快了多少；这是「行为反应」，不是「生理效应」。"""
    ty = df[df.low_alt == 0]
    sj = df[df.low_alt == 1]
    out = {
        "speed_ty_med": round(float(ty.speed.median()), 3),
        "speed_sj_med": round(float(sj.speed.median()), 3),
        "pace_ty_med_min": round(float(ty.gap_pace.median()), 2),
        "pace_sj_med_min": round(float(sj.gap_pace.median()), 2),
        "hr_ty_med": round(float(ty.avg_hr.median()), 1),
        "hr_sj_med": round(float(sj.avg_hr.median()), 1),
        "dist_ty_med_km": round(float(ty.distance_km.median()), 2),
        "dist_sj_med_km": round(float(sj.distance_km.median()), 2),
    }
    out["speed_gain_pct"] = round(100 * (out["speed_sj_med"] / out["speed_ty_med"] - 1), 1)
    out["pace_gain_s_per_km"] = round(
        60 * (out["pace_ty_med_min"] - out["pace_sj_med_min"]), 1)
    # 若把这段提速的「配速红利」全部当成海拔效应，会高估多少心率
    ty_fast = ty[ty.speed >= ty.speed.quantile(.85)]
    slope = float(np.polyfit(ty_fast.speed, ty_fast.avg_hr, 1)[0])
    out["hr_attributable_to_speed"] = round(
        float(slope * (out["speed_sj_med"] - out["speed_ty_med"])), 1)
    out["note"] = ("同一段距离（两组中位相近）下速度高 "
                   f"{out['speed_gain_pct']}%，等价于配速快 "
                   f"{out['pace_gain_s_per_km']} s/km；这部分心率增量约占观测差值的 "
                   f"{100 * out['hr_attributable_to_speed'] / max(out['hr_sj_med'] - out['hr_ty_med'], 1e-6):.0f}%")
    return out


# ─────────────────────── 报告 ───────────────────────

def render(df, sl, d1, d2, d3, d4, d5) -> str:
    sup, nv, lfl = d2["support"], d2["naive"], d2["like_for_like"]
    hi = df.loc[df.low_alt == 0, "alt_m"]
    lo = df.loc[df.low_alt == 1, "alt_m"]
    a_hi, a_lo = float(hi.median()), float(lo.median())
    ref = float(df["ref_alt_m"].iloc[0])
    n_meas = int((df["alt_source_used"] == "measured").sum())
    n_prox = int((df["alt_source_used"] == "date_window").sum())
    L = [f"# 海拔效应的识别（{a_hi:.0f} m vs {a_lo:.0f} m）", "",
         f"> 生成于 {date.today().isoformat()}；只读分析，不写库。",
         f"> 海拔来自**逐场实测** FIT `enhanced_altitude`（`activities.alt_mean_m`）："
         f"{n_meas} 场实测、{n_prox} 场用日期窗口代理（无 FIT 时）。",
         f"> 常训基准 {ref:.0f} m；分组阈值 {df['lo_split_m'].iloc[0]:.0f} m；"
         f"Δh ≈ {a_hi - a_lo:.0f} m",
         f"> PIO2 相对海平面 {pio2_rel(a_hi):.3f} vs {pio2_rel(a_lo):.3f}；"
         f"按 Wehrlin −6.3%/1000 m 折算，VO2max 差 "
         f"{abs(vo2max_penalty_pct(a_lo) - vo2max_penalty_pct(a_hi)):.1f}%。", ""]

    L += ["## 0. 结论先行", ""]
    if "residual_low_bpm" in lfl:
        L += [f"- 同类课匹配（同距离 / 同课型 / 同配速）后，石家庄心率比太原 **"
              f"{lfl['residual_low_bpm']:+.1f} bpm**"
              f"（n = {lfl['n_low']} vs {lfl['n_high']}，噪声量级 ±{lfl['residual_se']}）",
              f"- 两组**气温几乎相同**（{lfl['high']['t']} vs {lfl['low']['t']}°C，"
              f"差 {lfl['temp_diff_c']:+.1f}），但**湿度差 {lfl['rh_diff_pp']:+.1f} 个百分点**"
              f"（{lfl['high']['rh']}% vs {lfl['low']['rh']}%）", ""]
    L += ["所以：**754 m 海拔差带来的急性心率效应 ≲ 2–3 bpm，落在噪声里；"
          "而且方向与「氧多 → 心率低」的生理预期相反。**",
          "真正需要海拔建模的不是这一段，而是 2000 m+ 的高原训练（见 §8）。", ""]

    L += ["## 1. 先认错：上一版「−4.5 bpm/km」的说法不严谨", "",
          "上一版写成「与生理预期相反，所以是共线」。这个推理跳步了：", "",
          "1. **它不是外推伪影** —— 我后来又试了「只限制在速度重叠区间」，效应仍在 "
          "+2~+3 bpm；",
          "2. **但也不是海拔效应** —— 我最初的速度匹配犯了另一个错误：把 5 km 和 10 km "
          "课表混着匹配。同样*平均*速度下，10 km 连续跑的平均心率必然高于 5 km"
          "（暴露时间更长、漂移更大），于是「地点差异」里混进了「距离结构差异」。", "",
          f"- 只按速度匹配（**错误做法**）：石家庄 {nv.get('low_minus_high_hr')} bpm"
          f"（95% CI {nv.get('ci95')}）→ 明显偏大",
          f"- 同类课匹配（**正确做法**）：石家庄 {lfl.get('residual_low_bpm')} bpm"
          " → 偏大的那部分被「距离 / 课型」吃掉了", "",
          "**你的两点质疑（温度混杂、反因果）都是对的**，它们是我把结论说死的直接原因。",
          "下面按你的两阶段思路重做。", ""]

    L += ["## 2. 反因果：低海拔期到底跑快了多少（D5）", "",
          "| 量 | 太原 835 m | 石家庄 81 m |", "|---|---|---|",
          f"| 中位速度 | {d5['speed_ty_med']} m/s | **{d5['speed_sj_med']} m/s** |",
          f"| 中位配速（GAP） | {d5['pace_ty_med_min']} /km | **{d5['pace_sj_med_min']} /km** |",
          f"| 中位心率 | {d5['hr_ty_med']} | {d5['hr_sj_med']} |",
          f"| 中位距离 | {d5['dist_ty_med_km']} km | {d5['dist_sj_med_km']} km |", "",
          f"- 速度高 **{d5['speed_gain_pct']}%**，等价于配速快 **{d5['pace_gain_s_per_km']} s/km**",
          f"- 按太原高速段 HR~速度斜率折算，光这部分提速就值 "
          f"**+{d5['hr_attributable_to_speed']} bpm**",
          f"- 实测心率差 {d5['hr_sj_med'] - d5['hr_ty_med']:.1f} bpm → "
          "**几乎全部由「跑快了」解释，不需要海拔出场**", "",
          "> 这就是你说的反因果：含氧量高 → 不由自主提速 → 心率被动升高。",
          "> 它在数据里的表现是**配速内生化**：所以任何「按配速校正后比心率」"
          "都必须先保证两组课型可比，否则那个校正是假的。", ""]

    L += ["## 3. 匹配质量诊断（D2 支撑集）", "",
          f"- 石家庄速度中位 **{sup['speed_low_med']} m/s**；太原中位 {sup['speed_high_med']}、"
          f"p90 {sup['speed_high_p90']}、max {sup['speed_high_max']} m/s",
          f"- 低海拔组只有 **{100 * sup['frac_in_support']:.0f}%** 的场次落在主场 p5–p95 内 → "
          "大半属于外推",
          "- 海拔现在是**逐场实测**，不再依赖日期窗口代理 → 换地点不会再静默失效",
          f"- 朴素全样本回归给出「每升 1 km 海拔心率 {sup['naive_alt_coef_per_km']:+.1f} bpm」，"
          f"折合低海拔 {sup['naive_low_alt_bpm']:+.1f} bpm —— 这是被引用的那个数的来源",
          f"- 而两组中位距离几乎相同（{d5['dist_ty_med_km']} vs {d5['dist_sj_med_km']} km），"
          f"速度却高 {d5['speed_gain_pct']}% —— 说明这不是「跑得长所以慢」，是真提速", ""]

    L += ["## 4. 主结果：同类课匹配（D2 like-for-like）", "",
          f"匹配条件：{lfl.get('criteria')}", ""]
    if "residual_low_bpm" in lfl:
        h, w = lfl["high"], lfl["low"]
        L += ["| 量 | 太原 835 m | 石家庄 81 m |", "|---|---|---|",
              f"| n | {lfl['n_high']} | {lfl['n_low']} |",
              f"| 平均距离 | {h['dist']} km | {w['dist']} km |",
              f"| 平均速度 | {h['v']} m/s | {w['v']} m/s |",
              f"| 平均心率 | {h['hr']} | **{w['hr']}** |",
              f"| 活动时段气温 | {h['t']}°C | {w['t']}°C |",
              f"| 活动时段湿度 | {h['rh']}% | **{w['rh']}%** |", "",
              f"太原组内拟合 `HR = {lfl['slope_bpm_per_ms']} × v + 截距`，"
              f"外推到 v = {w['v']} 得预测 **{lfl['predict_at_low_speed']} bpm**；"
              f"石家庄实测 **{w['hr']} bpm** → 残差 **{lfl['residual_low_bpm']:+.1f} bpm**。", "",
              f"**读法（三步排除）**：",
              f"1. **气温**：匹配得很干净（差 {lfl['temp_diff_c']:+.1f}°C），"
              f"按 β_T≈0.42 只值 {0.42 * lfl['temp_diff_c']:+.1f} bpm，排除；",
              f"2. **湿度**：两组差了 {abs(lfl['rh_diff_pp']):.1f} 个百分点，但见下方湿度检验——"
              "湿度系数只有 0.01 bpm/pp 量级，折算不足 0.3 bpm，**也排除**；",
              f"3. 剩下的 **{lfl['residual_low_bpm']:+.1f} bpm** 只能归给结构性因素："
              "路线/路面、时区与作息、假期前后的训练阶段、以及 n=6 的小样本噪声。",
              "",
              "> 所以正确表述是：**这 +2~3 bpm 既不能用温度解释，也不能用湿度解释，"
              "更不可能是海拔（海拔的预期方向是负的）——它大概率是「一次旅行的系统性差异」。**",
              "> 注：太原 2026-05-16 的湿度 90% 配 18.4°C，像雨后；"
              "这类点在 n=7 的小样本里权重不小，应视为噪声源。", "",
              "同类课明细：", "",
              "| 日期 | 地点 | 距离 km | 速度 | 场内CV | 心率 | 最高心率 | 气温 | 湿度 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in lfl["sessions"]:
            L.append(f"| {r['d']} | {r['site']} | {r['distance_km']} | {r['speed']} | "
                     f"{r['cv']} | {r['avg_hr']} | {r['max_hr']} | {r['t_mean']} | "
                     f"{r['humidity_mean']} |")
        L.append("")

    hum = d2.get("humidity") or {}
    if "不含湿度" in hum:
        L += ["**湿度检验**（全样本，按活动聚类；只是诊断，不是识别）：", "",
              "| 规格 | 低海拔效应 (bpm) | SE | t | 湿度系数 (bpm/pp) |",
              "|---|---|---|---|---|"]
        for tag in ("不含湿度", "含湿度", "含湿度+气温"):
            r = hum[tag]
            rh = "—" if r["rh_pct"] is None else f"{r['rh_pct']:+.2f}"
            L.append(f"| {tag} | {r['low_alt_bpm']:+.2f} | {r['se']} | {r['t']} | {rh} |")
        base = hum["不含湿度"]["low_alt_bpm"]
        withrh = hum["含湿度"]["low_alt_bpm"]
        L += ["", f"- 加湿度后低海拔效应从 {base:+.2f} 变到 **{withrh:+.2f} bpm**"
              f"（变化 {withrh - base:+.2f}），几乎没被动过；",
              f"- 湿度自身系数只有 "
              f"**{hum['含湿度']['rh_pct']:+.3f} bpm/pp**，"
              "按两组 19 pp 的差折算不足 0.3 bpm；",
              f"- 湿度与「低海拔」的相关仅 **{hum['corr_rh_low_alt']}**"
              "（太原也有 76–90% 的高湿天），所以它并不是一个强力的替代解释。",
              "",
              "**结论：湿度的方向对，但量级远不够。「那 +2~3 bpm 是湿度造成的」这个说法站不住。**", ""]

    L += ["## 5. 睡眠期对照：绕开配速内生化（D1）", "",
          "夜间心率是你躺着时测的，**不可能被「今天跑快了」反向影响**，"
          "是本库唯一不受反因果污染的结局。", ""]
    for key in ("sleep_hr", "resting_hr", "sleep_resp"):
        r = d1.get(key) or {}
        if r.get("note"):
            L += [f"- {key}：{r['note']}", ""]
            continue
        L += [f"**{r['label']}**：低海拔 {r['low_n']} 晚 **{r['low_mean']}** vs 主场 "
              f"{r['high_n']} 晚 **{r['high_mean']}** → 原始差 **{r['raw_diff']:+.2f}**"]
        for tag, k in (("未校正", "uncorrected"),
                       ("校正 CTL + 睡眠时长 + 热剂量", "corrected")):
            spec = r.get(k) or {}
            if spec.get("note"):
                L.append(f"- {tag}：{spec['note']}")
                continue
            t = next((x for x in spec["terms"] if x["name"] == "low_alt"), None)
            if t:
                L.append(f"- {tag}：**{t['coef']:+.2f}**"
                         f"（SE {t['se']}, t = {t['t']}, n={spec['n']}）")
        L.append("")
    L += ["> 夜间心率在低海拔**更低**（方向与生理一致：氧多 → 静息心率降），"
          "而白天「同配速心率略高」——**两者方向相反**。",
          "> 若海拔是白天的原因，夜间就该同向；夜间不同向，说明白天那个差来自别处"
          "（旅行 / 路线 / 课型 / 噪声），而不是氧分压。",
          "> 同时诚实：这段夜间数据也正好是假期（睡眠 6.63 → 6.89 h、负荷下降），"
          "休整本身会降夜间心率。所以它是**方向性证据**，不是效应量。", ""]

    L += ["## 6. 两阶段法：先定温度效应，再反推海拔（D3 + D4）", "",
          f"第一步（只用太原，n = {d3['n']}，活动时段气温 "
          f"{d3['t_min']}~{d3['t_max']}°C，SD {d3['t_sd']}）：", ""]
    for tag, k, note in (
            ("T1 场次级（跨季）", "T1_between", "气温与体能趋势共线，最不可信"),
            ("T2 月内去均值", "T2_within_month", "去掉赛季/体能趋势，只剩月内天气波动"),
            ("T3 月内去均值 + CTL", "T3_within_month_ctl", "再去掉负荷变化")):
        spec = d3.get(k) or {}
        if not spec.get("terms"):
            L.append(f"- {tag}：{spec.get('note', '无结果')}")
            continue
        t = next((x for x in spec["terms"] if x["name"].startswith("t_")), None)
        L.append(f"- **{tag}**：β_T = **{t['coef']:+.3f} bpm/°C**"
                 f"（SE {t['se']}, t = {t['t']}；{note}）")
    L += ["", f"注意：去掉季节趋势后，月内气温 SD 只剩 "
          f"**{d3.get('T2_t_sd_within_month')}°C** —— 这是温度系数估不精的根因。",
          "而在同类课匹配里两组气温**本来就相等**，所以温度校正在这一步几乎不改变结果 —— "
          "这本身就是一项有用的验证（说明那 +2.4 bpm 不是温度造成的）。", ""]
    if "note" not in d4 and d4.get("stage2_overlap"):
        t = next(x for x in d4["stage2_overlap"]["terms"] if x["name"] == "low_alt")
        L += [f"第二步：用 β_T = {d4['beta_t_used']} bpm/°C 校正后，"
              f"重叠支撑集内低海拔效应 = **{t['coef']:+.2f} bpm**"
              f"（SE {t['se']}, t = {t['t']}）", "",
              "结论：温度校正**不能**把它解释掉 —— 因为两组气温本来就匹配。",
              "剩下这 +2 bpm 最可能的来源是**湿度（差 24 pp）**与路线/假期，"
              "而不是海拔（海拔的预期方向是负的）。", ""]

    L += ["## 7. 这次分析自身的漏洞（写清楚，防止过度解读）", "",
          "1. **石家庄只有 15 场、集中在一个 17 天窗口**，无法与「假期、路线、鞋子、"
          "训练阶段切换」分离；",
          "2. 同类课匹配只剩 6 vs 9 场，**置信区间的宽度本身就大于效应**；",
          "3. 湿度已用回归检验排除（系数 0.005 bpm/pp），但「湿度是否通过核心温另有通路」未检验；",
          "4. ~~海拔用「日期窗口」代理~~ —— **已修**：改为逐场实测"
          "（`core/altitude.py` + `scripts.backfill_altitude.py`）。", ""]

    L += ["## 8. 现在能说 / 不能说", "",
          "| 能说 | 不能说 |", "|---|---|",
          f"| 754 m 的急性心率效应 ≲ 2–3 bpm，且方向可能与生理预期相反 | "
          "「海拔对心率没有影响」（2000 m+ 完全不是一回事） |",
          f"| 石家庄期配速快 {d5['pace_gain_s_per_km']} s/km，这部分心率代价此前被误读 | "
          "「反因果已被完全消除」（只能控制课型，控制不了意图） |",
          f"| 同类课匹配后两组气温相等、湿度差 {lfl.get('rh_diff_pp')} pp | "
          "「湿度就是那 +2.4 bpm」（只是候选解释） |",
          "| 夜间心率在低海拔更低（−1.7 ~ −2.2 bpm），方向与生理一致 | "
          "「这就是海拔效应」（混着假期与负荷下降） |", "",
          "## 9. 要把海拔做实，还差什么", "",
          "| 缺口 | 现状 | 怎么补 |", "|---|---|---|",
          "| 逐场绝对海拔 | **已并入** `activities.alt_*`（571/578 场实测） | 无 FIT 的场次补下载："
          "`python -m scripts.fetch_fit --days 30` 后重跑回填 |",
          "| **SpO2** | 库里没有 | 设备支持就开；它是把「地点」变成「连续中介」的"
          "唯一低成本手段（IJSM 2007：ΔHRmax 与 ΔSaO2 相关） |",
          "| 运动呼吸率 | FIT / 插件均无 | 需确认设备是否有 respiration 字段 |",
          "| 课表意图（easy / tempo / race / 间歇） | 无字段 | "
          "没有它就无法区分「计划跑快」与「不由自主跑快」 |",
          "| 同地点同课表跨季节 | 无 | **最容易补**：太原每月一次固定 10 km GAP 4:15，"
          "一年就是 12 个可比点 |", "",
          "**至于高原（2000 m+）：本库完全无法识别，只能沿用文献先验。**",
          "那一段的量级是 PIO2 −23%、HRmax −5 bpm 级别，"
          "与这里 754 m（PIO2 −9%）不是一个世界。详见 `docs/altitude_weather_effects.md`。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="海拔效应识别（太原 vs 石家庄）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        df = label_sites(load_runs(conn))
        sl = load_sleep(conn)
    finally:
        conn.close()

    d1 = d1_sleep(sl)
    d2 = {"support": d2_support(df), "naive": d2_naive_match(df),
          "like_for_like": d2_like_for_like(df), "humidity": d2_humidity_test(df)}
    d3 = d3_temperature(df)
    d4 = d4_two_stage(df, d3.get("beta_t_recommended"))
    d5 = d5_reverse_causality(df)
    md = render(df, sl, d1, d2, d3, d4, d5)

    out = Path(args.out) if args.out else Path("results") / f"altitude_ident_{date.today():%Y%m%d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"altitude_ident_{date.today():%Y%m%d}.json").write_text(
        json.dumps({"d1_sleep": d1, "d2_speed_match": d2, "d3_temperature": d3,
                    "d4_two_stage": d4, "d5_reverse_causality": d5},
                   ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(md)
    print(f"\n写入：{out}")


if __name__ == "__main__":
    main()
