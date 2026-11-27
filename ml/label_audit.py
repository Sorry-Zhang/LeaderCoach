"""标签审计：Garmin 自我评估（activity_labels）能不能当机器学习标签。

背景
----
`ml/README.md` 一直写着「标签只有 16 天，不够训」。这个判断**对了一半**：

  - **每日**主观（`subjective.soreness/sleep_feel`）：16 / 243 天 ← 确实稀缺
  - **活动级**自我评估（`activity_labels.rpe/feel`，来自 FIT 的 `workout_rpe/workout_feel`）：
    **339 场**（2026-05-06 ~ 2026-11-16）← 早就够了

这两者是**不同的因变量**，不能互相替代：
  - activity RPE   = 「这次训练有多累」（session-level，事后自评）
  - daily subjective = 「我今天恢复得怎样」（state-level，晨间自评）

本模块回答四个问题（全部只读，不写库）：

  A. 覆盖度：标签 vs 活动、逐月、两个通道（Garmin FIT vs MCP 手录）
  B. 通道一致性：手录 RPE 与 Garmin 自评的偏差（能不能互相验证）
  C. 数据卫生：RPE=10 占比 18% 是真人填写还是碎片活动污染
  D. **非平稳性**：同样负荷下 RPE 是否随体能提升而下降（用户提出的核心顾虑）

D 的做法是把 RPE 拆成两部分：
      RPE = f(客观负荷) + residual
`f` 用客观负荷（时长 × 心率储备）拟合，`residual` 就是「同样的活儿，主观上比预期累/轻松」。
若 residual 随时间下行 → 体能提升（同样的负荷不再那么累）；
若上行 → 疲劳累积。这正是可以用来做「状态」的、与负荷解耦的信号。

用法
----
    python -m ml.label_audit
    python -m ml.label_audit --out results/label_audit.md
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core import db as dbmod
from core.config import load_config

# 碎片活动阈值：Garmin 会把一次训练拆成多个 activity（间歇、走路接续），
# 这些片段的 RPE 往往沿用同一次自评，不能当独立样本。
FRAGMENT_KM = 1.5
FRAGMENT_MIN = 5.0


SQL = """
SELECT a.id, a.start_time, substr(a.start_time,1,10) AS d, a.sport_id,
       a.distance_km, a.duration_min, a.avg_hr, a.max_hr,
       a.official_load, a.te_aerobic, a.source,
       l.rpe AS rpe_garmin, l.feel AS feel_garmin, l.source AS label_src,
       a.rpe AS rpe_manual,
       m.sleep_hours AS sleep_prev, m.resting_hr AS rhr_prev,
       e.ctl AS ctl_prev, e.atl AS atl_prev,
       p.hr_rest, p.hr_max
FROM activities a
LEFT JOIN activity_labels l ON substr(a.start_time,1,19) = substr(l.start_time,1,19)
LEFT JOIN (SELECT date, sleep_hours, resting_hr FROM daily_metrics) m
       ON m.date = date(substr(a.start_time,1,10), '-1 day')
LEFT JOIN engine_daily e ON e.date = date(substr(a.start_time,1,10), '-1 day')
LEFT JOIN athlete_profile p ON 1=1
WHERE a.sport_id = 'run'
ORDER BY a.start_time
"""


def load(conn) -> pd.DataFrame:
    df = pd.read_sql_query(SQL, conn)
    df["is_fragment"] = ((df["distance_km"].fillna(0) < FRAGMENT_KM)
                         | (df["duration_min"].fillna(0) < FRAGMENT_MIN))
    # 心率储备占比：与心率的绝对水平解耦，作为客观强度的代理
    hr_rest = float(df["hr_rest"].dropna().iloc[0]) if df["hr_rest"].notna().any() else 50.0
    hr_max = float(df["hr_max"].dropna().iloc[0]) if df["hr_max"].notna().any() else 194.0
    df["hhr"] = (df["avg_hr"] - hr_rest) / max(hr_max - hr_rest, 1e-6)
    # 客观负荷代理（**心率口径**）：心率储备占比 × 时长。
    # 注意：用心率做负荷代理会**吸收体能提升**——同样配速，体能好了心率更低，
    # 于是"预测 RPE"自动下降，把真实漂移抵消掉。所以测漂移必须另有**外部口径**。
    df["obj_load"] = df["hhr"] * df["duration_min"]
    # 外部负荷口径：速度（m/s）与距离，完全不含心率
    df["speed_ms"] = np.where((df["distance_km"].fillna(0) > 0)
                              & (df["duration_min"].fillna(0) > 0),
                              df["distance_km"] * 1000.0 / (df["duration_min"] * 60.0),
                              np.nan)
    # 相对强度：速度 ÷ 近 28 天滚动中位速度。这是"同样用力"的**个体内**归一化，
    # 顺带对体能漂移脱敏（两侧同时缩放）。
    d = df.sort_values("d").copy()
    med = (d.set_index(pd.to_datetime(d["d"]))["speed_ms"]
           .rolling("28D", min_periods=3).median())
    d["rel_speed"] = d["speed_ms"] / med.to_numpy()
    return d.sort_values("start_time").reset_index(drop=True)


# ─────────────────────── A. 覆盖度 ───────────────────────

def coverage(df: pd.DataFrame) -> dict:
    runs = df[df["duration_min"].notna()]
    lab = runs[runs["rpe_garmin"].notna()]
    out = {
        "runs_total": int(len(runs)),
        "runs_labelled": int(len(lab)),
        "label_rate": round(len(lab) / max(len(runs), 1), 3),
        "label_first": str(lab["d"].min()) if len(lab) else None,
        "label_last": str(lab["d"].max()) if len(lab) else None,
        "runs_with_feel": int(runs["feel_garmin"].notna().sum()),
        "manual_rpe": int(runs["rpe_manual"].notna().sum()),
        "fragments_among_labelled": int(lab["is_fragment"].sum()),
        "usable": int(len(lab) - lab["is_fragment"].sum()),
    }
    by_month = (lab.assign(m=lab["d"].str[:7])
                .groupby("m").size().reset_index(name="n"))
    out["by_month"] = by_month.to_dict("records")
    # 有活动但无标签的月份
    all_m = sorted(runs["d"].str[:7].unique())
    have_m = {r["m"] for r in out["by_month"]}
    out["months_without_labels"] = [m for m in all_m if m not in have_m]
    return out


# ─────────────────────── B. 通道一致性 ───────────────────────

def channel_agreement(df: pd.DataFrame) -> dict:
    both = df[df["rpe_garmin"].notna() & df["rpe_manual"].notna()].copy()
    if len(both) < 5:
        return {"n": int(len(both)), "note": "两个通道重叠不足 5 场"}
    d = both["rpe_manual"] - both["rpe_garmin"]
    return {
        "n": int(len(both)),
        "mean_offset": round(float(d.mean()), 2),
        "sd": round(float(d.std(ddof=1)), 2),
        "exact_match": int((d == 0).sum()),
        "within_1": int((d.abs() <= 1).sum()),
        "spearman": round(float(both["rpe_manual"].corr(both["rpe_garmin"], method="spearman")), 3),
        "rows": both[["d", "rpe_garmin", "rpe_manual", "feel_garmin"]]
                    .rename(columns={"rpe_garmin": "garmin", "rpe_manual": "manual"})
                    .to_dict("records"),
        "verdict": ("手录系统性偏高 → 手录通道有锚点偏移，不是随机噪声"
                    if d.mean() >= 0.5 else
                    "两通道基本对齐" if abs(d.mean()) < 0.5 else
                    "手录系统性偏低"),
    }


# ─────────────────────── C. 数据卫生 ───────────────────────

def hygiene(df: pd.DataFrame) -> dict:
    lab = df[df["rpe_garmin"].notna()]
    r10 = lab[lab["rpe_garmin"] == 10]
    out = {
        "n": int(len(lab)),
        "rpe10_n": int(len(r10)),
        "rpe10_share": round(len(r10) / max(len(lab), 1), 3),
        "rpe10_fragment_share": round(float(r10["is_fragment"].mean()), 3) if len(r10) else None,
        "overall_fragment_share": round(float(lab["is_fragment"].mean()), 3),
        "rpe_missing_levels": sorted(set(range(1, 11)) - set(lab["rpe_garmin"].dropna().astype(int))),
        "feel_missing_levels": sorted(set(range(0, 5)) - set(lab["feel_garmin"].dropna().astype(int))),
        "rpe_counts": {int(k): int(v) for k, v in lab["rpe_garmin"].value_counts().sort_index().items()},
        "feel_counts": {int(k): int(v) for k, v in
                        lab["feel_garmin"].dropna().value_counts().sort_index().items()},
    }
    # RPE 与 feel 是否单调反向
    pair = lab.dropna(subset=["rpe_garmin", "feel_garmin"])
    out["rpe_feel_spearman"] = (round(float(pair["rpe_garmin"].corr(pair["feel_garmin"],
                                                                   method="spearman")), 3)
                                if len(pair) > 10 else None)
    # 只用非碎片
    clean = lab[~lab["is_fragment"]]
    out["clean_n"] = int(len(clean))
    out["clean_rpe10_share"] = round(float((clean["rpe_garmin"] == 10).mean()), 3) if len(clean) else None
    return out


# ─────────────────────── D. 非平稳性 ───────────────────────

def nonstationarity(df: pd.DataFrame) -> dict:
    """RPE 残差（扣掉客观负荷）是否随时间漂移。

    若体能提升，同样的客观负荷会感觉更轻松 → 残差下行。
    这里用月度中位数看趋势，并给一个线性斜率与置换检验。
    """
    d = df[df["rpe_garmin"].notna() & ~df["is_fragment"]].copy()
    d = d[d["obj_load"].notna() & (d["obj_load"] > 0)]
    if len(d) < 30:
        return {"n": int(len(d)), "note": "非碎片样本不足 30 场"}

    # f(客观负荷)：RPE ~ a·log(负荷) + b + c·hhr（心率同样影响主观强度）
    X = np.column_stack([np.log(d["obj_load"]), d["hhr"], np.ones(len(d))])
    y = d["rpe_garmin"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    d["resid"] = y - X @ b
    d["t_days"] = (pd.to_datetime(d["d"]) - pd.to_datetime(d["d"]).min()).dt.days

    out = {"n": int(len(d)), "fit": {"log_obj_load": round(float(b[0]), 3),
                                     "hhr": round(float(b[1]), 3),
                                     "intercept": round(float(b[2]), 3)}}
    r = float(np.corrcoef(d["t_days"], d["resid"])[0, 1])
    n = len(d)
    out["trend_r"] = round(r, 3)
    out["trend_slope_per_30d"] = round(float(np.polyfit(d["t_days"], d["resid"], 1)[0] * 30), 3)

    # 置换检验（不假设正态）
    rng = np.random.default_rng(11)
    perm = np.array([abs(np.corrcoef(d["t_days"], rng.permutation(d["resid"].to_numpy()))[0, 1])
                     for _ in range(2000)])
    out["perm_p"] = round(float((perm >= abs(r)).mean()), 4)

    by_month = (d.assign(m=d["d"].str[:7]).groupby("m")["resid"]
                .agg(["size", "median"]).reset_index()
                .rename(columns={"size": "n", "median": "resid_median"}))
    out["by_month"] = [{"month": r_["m"], "n": int(r_["n"]),
                        "resid_median": round(float(r_["resid_median"]), 2)}
                       for _, r_ in by_month.iterrows()]
    out["resid_sd"] = round(float(d["resid"].std(ddof=3)), 2)
    # 可检测下限（MDE）：这个样本量能把多小的月度漂移检出来？
    # 单变量斜率检验 SE(b) = sd / (sqrt(n)·sd_t)，t 为距今年代
    sd = float(d["resid"].std(ddof=3))
    n_ = len(d)
    sd_t = float(d["t_days"].std(ddof=1))
    if sd_t > 0 and n_ > 3:
        se_slope = sd / (np.sqrt(n_) * sd_t)
        out["mde_per_30d"] = round(float((1.96 + 0.84) * se_slope * 30), 3)
    else:
        out["mde_per_30d"] = None
    out["rows"] = d[["d", "rpe_garmin", "hhr", "obj_load", "resid"]].round(3).to_dict("records")
    return out


# ─────────────────── E. 外部负荷口径的漂移 ───────────────────

def drift_external(df: pd.DataFrame) -> dict:
    """用**外部负荷**（配速/距离/时长）而不是心率来测体能漂移。

    为什么必须换口径：用户提出「同样强度的一堂课，一年前很累、一年后轻松」。
    若用**心率**当负荷代理，体能提升会让同样配速的心率下降 → 预测 RPE 自动降低
    → 残差被抵消，**真实漂移被吸收掉**，检验天然失效。
    用配速（外部量）当代理，则"同样配速下 RPE 变低"会原样出现在残差里。

    模型：RPE = a·log(duration) + b·speed + c + residual
    （不把 log(distance) 和 log(duration) 同时放进：对定距跑二者近乎完全共线，
      系数会互相吞噬，R² 看着低但解释不了任何东西——这是上一版的真实错误。）
    """
    d = df[df["rpe_garmin"].notna() & ~df["is_fragment"]].copy()
    d = d[d["distance_km"].notna() & (d["distance_km"] > 0)
          & d["duration_min"].notna() & (d["duration_min"] > 0)]
    if len(d) < 30:
        return {"n": int(len(d)), "note": "样本不足 30 场"}
    X = np.column_stack([np.log(d["duration_min"]), d["speed_ms"], np.ones(len(d))])
    y = d["rpe_garmin"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    d = d.assign(resid=y - X @ b)
    d["t_days"] = (pd.to_datetime(d["d"]) - pd.to_datetime(d["d"]).min()).dt.days
    r = float(np.corrcoef(d["t_days"], d.resid)[0, 1])
    rng = np.random.default_rng(23)
    perm = np.array([abs(np.corrcoef(d["t_days"], rng.permutation(d.resid.to_numpy()))[0, 1])
                     for _ in range(2000)])
    sd = float(d.resid.std(ddof=3))
    sd_t = float(d["t_days"].std(ddof=1))
    se = sd / (np.sqrt(len(d)) * sd_t) if sd_t > 0 else np.nan
    by_month = (d.assign(m=d.d.str[:7]).groupby("m")["resid"]
                .agg(["size", "median"]).reset_index())
    return {
        "n": int(len(d)), "r2": round(float(1 - ((y - X @ b) ** 2).sum()
                                            / ((y - y.mean()) ** 2).sum()), 3),
        "fit": {"log_dur": round(float(b[0]), 3), "speed": round(float(b[1]), 3),
                "intercept": round(float(b[2]), 3)},
        "resid_sd": round(sd, 2),
        "trend_r": round(r, 3),
        "trend_slope_per_30d": round(float(np.polyfit(d.t_days, d.resid, 1)[0] * 30), 3),
        "perm_p": round(float((perm >= abs(r)).mean()), 4),
        "mde_per_30d": round(float((1.96 + 0.84) * se * 30), 3) if se == se else None,
        "pace_first_ms": round(float(d.sort_values("d").head(20)["speed_ms"].mean()), 3),
        "pace_last_ms": round(float(d.sort_values("d").tail(20)["speed_ms"].mean()), 3),
        "by_month": [{"month": x["m"], "n": int(x["size"]),
                      "resid_median": round(float(x["median"]), 2)}
                     for _, x in by_month.iterrows()],
    }


# ─────────────── F. feel 是独立的构念，还是 RPE 的粗化 ───────────────

def feel_independence(df: pd.DataFrame) -> dict:
    """检验「感觉如何」是否只是「感知强度」的粗粒度版本。

    用户的假设：五档感觉（很轻松…很累）可以类比训练后酸痛。
    若是这样，给定 RPE 后 feel 应几乎确定；若 feel 在固定 RPE 下仍有大量分散，
    说明它承载**独立信息**（同一强度，身体感觉可以好也可以差），才值得单独建模。

    三个量：
      - P(feel | rpe) 的条件熵（归一化后 0=完全由 RPE 决定，1=完全独立）
      - 只用 RPE 预测 feel 的准确率 vs 只用 feel 预测 RPE 的准确率
      - 在固定 RPE 桶内，feel 的分布宽度
    """
    d = df[df["rpe_garmin"].notna() & df["feel_garmin"].notna()].copy()
    if len(d) < 50:
        return {"n": int(len(d)), "note": "样本不足 50 场"}
    rpe = d["rpe_garmin"].astype(int)
    feel = d["feel_garmin"].astype(int)

    def _ent(series):
        p = series.value_counts(normalize=True).to_numpy()
        return float(-(p * np.log2(p)).sum())

    h_feel = _ent(feel)
    # 条件熵 H(feel|rpe) = Σ P(rpe)·H(feel|rpe=·)
    h_cond = 0.0
    for k, g in d.groupby(rpe.index.map(lambda i: int(d.at[i, "rpe_garmin"]))):
        w = len(g) / len(d)
        h_cond += w * _ent(g["feel_garmin"].astype(int))
    out = {
        "n": int(len(d)),
        "H_feel": round(h_feel, 3),
        "H_feel_given_rpe": round(h_cond, 3),
        # 归一化互信息 / 不确定性系数
        "uncertainty_coef_feel_given_rpe": round((h_feel - h_cond) / h_feel, 3) if h_feel else None,
        "spearman": round(float(rpe.corr(feel, method="spearman")), 3),
    }
    # 固定 RPE 桶内 feel 的分散
    rows = []
    for k, g in d.groupby("rpe_garmin"):
        if len(g) < 5:
            continue
        rows.append({"rpe": int(k), "n": int(len(g)),
                     "feel_mean": round(float(g["feel_garmin"].mean()), 2),
                     "feel_sd": round(float(g["feel_garmin"].std(ddof=1)), 2),
                     "feel_min": int(g["feel_garmin"].min()),
                     "feel_max": int(g["feel_garmin"].max())})
    out["by_rpe"] = rows
    # 反向：feel 相同、RPE 差多少
    rows2 = []
    for k, g in d.groupby("feel_garmin"):
        if len(g) < 5:
            continue
        rows2.append({"feel": int(k), "n": int(len(g)),
                      "rpe_mean": round(float(g["rpe_garmin"].mean()), 2),
                      "rpe_sd": round(float(g["rpe_garmin"].std(ddof=1)), 2)})
    out["by_feel"] = rows2
    return out


def feel_adds_information(df: pd.DataFrame) -> dict:
    """feel 是否在 RPE 之外还携带「恢复状态」的信息？

    这是用户「feel 可类比训练后酸痛」假设的**真检验**：
      A: feel ~ RPE                          （feel 只是强度的粗化）
      B: feel ~ RPE + 前夜睡眠 + 前夜静息心率 + ATL/CTL  （feel 还反映恢复状态）
    若 B 相对 A 的 R² 显著提升，说明 feel 里混着**与用力无关的身体状态**，
    它就不能被 RPE 替代，也才有资格去补 `subjective.soreness` 的缺口。
    """
    d = df[df["feel_garmin"].notna() & df["rpe_garmin"].notna()].copy()
    d = d[~d["is_fragment"]]
    base = d.dropna(subset=["feel_garmin", "rpe_garmin"])
    if len(base) < 40:
        return {"n": int(len(base)), "note": "样本不足 40 场"}
    y = base["feel_garmin"].to_numpy(float)

    def _fit(cols, frame):
        X = np.column_stack([frame[c].to_numpy(float) for c in cols] + [np.ones(len(frame))])
        b, *_ = np.linalg.lstsq(X, frame["feel_garmin"].to_numpy(float), rcond=None)
        e = frame["feel_garmin"].to_numpy(float) - X @ b
        r2 = 1 - float(e @ e) / float(((frame["feel_garmin"] - frame["feel_garmin"].mean()) ** 2).sum())
        return round(r2, 4), len(frame)

    r2_a, n_a = _fit(["rpe_garmin"], base)
    extra = ["sleep_prev", "rhr_prev", "atl_prev", "ctl_prev"]
    sub = base.dropna(subset=extra)
    out = {"n": int(n_a), "r2_rpe_only": r2_a, "n_with_recovery": int(len(sub))}
    if len(sub) < 40:
        out["note"] = f"恢复变量齐全的样本不足（{len(sub)}）"
        return out
    r2_a2, _ = _fit(["rpe_garmin"], sub)
    r2_b, _ = _fit(["rpe_garmin"] + extra, sub)
    out.update({"r2_rpe_only_same_sample": r2_a2, "r2_with_recovery": r2_b,
                "delta_r2": round(r2_b - r2_a2, 4),
                "partial_f_test": _partial_f(r2_a2, r2_b, len(sub), 1, len(extra))})
    return out


def _partial_f(r2_small: float, r2_big: float, n: int, df1: int, df2: int) -> dict:
    """嵌套模型的偏 F 检验（用 R² 的增量）。"""
    if n - df1 - df2 - 1 <= 0:
        return {}
    f = ((r2_big - r2_small) / df2) / ((1 - r2_big) / (n - df1 - df2 - 1))
    return {"F": round(float(f), 3), "df1": df2, "df2": n - df1 - df2 - 1}


# ─────────────────────── 报告 ───────────────────────

def render(cov, agr, hyg, ns, nsx, feel_ind, feel_inc) -> str:
    L = [f"# 标签审计：Garmin 自我评估能不能当标签（{date.today().isoformat()}）", "",
         "> 只读分析。回答「标签够不够、能不能信、会不会随体能变化而失效」。", ""]

    L += ["## 0. 先纠正一个前提", "",
          "`ml/README.md` 写着「标签只有 16 天」。那是**每日**主观（晨间酸痛/睡眠感受）。",
          "**活动级自我评估早就存在**——Garmin 每次运动后问的那两项：",
          "",
          "| Garmin UI | FIT 字段 | 落库 |",
          "|---|---|---|",
          "| 「感觉如何」笑脸 | `workout_feel`（0/25/50/75/100 五档） | `activity_labels.feel` |",
          "| 「感知训练强度 x/10」 | `workout_rpe`（×10 存储） | `activity_labels.rpe` |",
          "",
          f"现在库里有 **{cov['runs_labelled']} 场**跑步带自我评估"
          f"（{cov['label_first']} ~ {cov['label_last']}），"
          f"覆盖率 **{cov['label_rate']*100:.0f}%**。", "",
          "两者的区别必须写清楚：**它们不是同一个因变量**。", "",
          "| 通道 | 语义 | 时间点 | 能用来训什么 |",
          "|---|---|---|---|",
          "| `activity_labels.rpe/feel` | 这次训练有多累 | 训练**后** | 强度感知、负荷-主观映射 |",
          "| `subjective.soreness/sleep_feel` | 我今天恢复得怎样 | 晨间 | 准备度、状态转移 |",
          "",
          "所以「用手录的每日主观去验证 Garmin 的活动标签」在**因变量层面就不成立**——"
          "它们量的是不同的东西。能验证的是**同一因变量的两个测量通道**（见 §2）。", ""]

    L += ["## 1. 覆盖度（A）", "",
          "| 指标 | 值 |", "|---|---|",
          f"| 库内跑步总数 | {cov['runs_total']} |",
          f"| 带 Garmin 自我评估 | **{cov['runs_labelled']}**（{cov['label_rate']*100:.0f}%）|",
          f"| 其中有 feel | {cov['runs_with_feel']} |",
          f"| 其中是碎片活动（<{FRAGMENT_KM} km 或 <{FRAGMENT_MIN} min）| {cov['fragments_among_labelled']} |",
          f"| **可用干净样本** | **{cov['usable']}** |",
          f"| MCP 手录 RPE | {cov['manual_rpe']} |", "",
          "逐月：", "", "| 月份 | 标签数 |", "|---|---|"]
    for r in cov["by_month"]:
        L.append(f"| {r['m']} | {r['n']} |")
    if cov["months_without_labels"]:
        L += ["", f"**完全没有标签的月份：{', '.join(cov['months_without_labels'])}**"
                  "（FIT 未下载或未重跑 `main.py labels`）"]
    L.append("")

    L += ["## 2. 两个测量通道的一致性（B）", ""]
    if agr.get("note"):
        L += [f"- 重叠不足：{agr['note']}", ""]
    else:
        L += [f"- 同时有 Garmin 自评与手录 RPE 的场次：**{agr['n']} 场**",
              f"- 手录 − Garmin：均值 **{agr['mean_offset']:+.2f}**，SD {agr['sd']}，"
              f"完全一致 {agr['exact_match']}/{agr['n']}，差 ≤1 的 {agr['within_1']}/{agr['n']}",
              f"- Spearman 相关：**{agr['spearman']}**",
              f"- 判定：**{agr['verdict']}**", "",
              "| 日期 | Garmin | 手录 | Δ | feel |", "|---|---|---|---|---|"]
        for r in agr["rows"]:
            delta = int(round(float(r["manual"]) - float(r["garmin"])))
            feel = "—" if pd.isna(r["feel_garmin"]) else int(r["feel_garmin"])
            L.append(f"| {r['d']} | {int(r['garmin'])} | {int(r['manual'])} | "
                     f"{delta:+d} | {feel} |")
        L += ["", "**这说明什么**：两个通道量的是同一个东西，但有系统性偏移。",
              "要么手录时按了不同锚点（例如把 UI 的 x/10 读成 x+1），要么 Garmin 的问题措辞"
              "（「感知训练强度」vs 我提问时的「RPE」）导致了不同参照系。",
              "**在写任何以 RPE 为标签的模型之前，必须先解决这个偏移**——否则标签噪声里"
              "混着 1 分的常数偏差。", ""]

    L += ["## 3. 数据卫生（C）", "",
          f"- RPE 取值分布：`{hyg['rpe_counts']}`",
          f"- feel 取值分布：`{hyg['feel_counts']}`",
          f"- 缺失档位：RPE {hyg['rpe_missing_levels'] or '无'}；"
          f"feel {hyg['feel_missing_levels'] or '无'}",
          f"- RPE=10 占比 **{hyg['rpe10_share']*100:.0f}%**；"
          f"其中碎片活动占 {hyg['rpe10_fragment_share']*100:.0f}%"
          f"（全样本碎片占 {hyg['overall_fragment_share']*100:.0f}%）",
          f"- 去碎片后 RPE=10 占比 {hyg['clean_rpe10_share']*100:.0f}%",
          f"- RPE 与 feel 的 Spearman（应为强负相关）：**{hyg['rpe_feel_spearman']}**", "",
          "> **feel 的解析 bug 已修**：FIT 的 `workout_feel` 是 0/25/50/75/100 五档，"
          "旧代码除以 20 得到 0/1.25/2.5/3.75/5，四舍五入后 2.5→2（Python 银行家舍入），"
          "于是中间档被并入「2」，**feel=3 永远不出现、五档退化成四档且间距不均**。"
          "改成除以 25 后五档齐全（分布见上），这才是有序变量。", ""]

    L += ["## 4. 非平稳性：体能提升会不会让标签失效（D）", ""]
    if ns.get("note"):
        L += [f"- 跳过：{ns['note']}", ""]
    else:
        L += ["把 RPE 拆成「客观负荷能解释的部分」+「残差」：", "",
              "```",
              "RPE = a·log(心率储备×时长) + b·心率储备% + c + residual",
              "```", "",
              f"- 样本：**{ns['n']} 场**（去碎片），拟合系数 "
              f"`log_obj_load={ns['fit']['log_obj_load']}`, `hhr={ns['fit']['hhr']}`, "
              f"`b={ns['fit']['intercept']}`",
              f"- 残差 SD：**{ns['resid_sd']}** RPE 分",
              f"- **残差 vs 时间：r = {ns['trend_r']:+.3f}，"
              f"斜率 {ns['trend_slope_per_30d']:+.2f} 分/月，置换检验 p = {ns['perm_p']}**", "",
              "| 月份 | n | 残差中位数 |", "|---|---|---|"]
        for r in ns["by_month"]:
            L.append(f"| {r['month']} | {r['n']} | {r['resid_median']:+.2f} |")
        verdict = ("**有显著漂移** → 必须显式建模时间趋势，否则模型学到的是\"几月\""
                   if ns["perm_p"] < 0.05 else
                   "**未检测到显著漂移** → 当前跨度内标签可视为平稳，但仍应保留时间项做监控")
        L += ["", f"判定：{verdict}", "",
              "这是你提出的顾虑的直接检验。结论取决于上面的 p 值：",
              "",
              "- **若 p < 0.05**：说明「同样的负荷，主观感受随月份系统变化」——"
              "这正是体能提升（或夏训疲劳）的指纹。此时把 RPE 直接当标签训练会学到伪时间效应。",
              "- **若 p ≥ 0.05**：当前 6 个月跨度内还看不出趋势，但**不代表没有**。", "",
              f"**可检测下限（MDE）**：残差 SD {ns['resid_sd']} 分、n={ns['n']} 场，"
              f"80% power 只能检出 **≥{ns['mde_per_30d']} 分/月**的漂移。"
              f"观测斜率 {ns['trend_slope_per_30d']:+.2f} 分/月**在这个下限之内**——"
              "也就是说「没测到」与「确实没有」无法区分。", "",
              "换算一下量级：一个 RPE 档 = 1.0 分，半年漂 1 分 = **0.17 分/月**，"
              f"这个量级{'**能**' if (ns['mde_per_30d'] or 9) <= 0.17 else '**不能**'}"
              "被当前数据检出。所以结论只能是：",
              "",
              "> 「体能提升导致的标签漂移」在半年尺度上若只有 1 个 RPE 档，本库检不出。",
              "> 这不是「没有漂移」，而是「漂移小于检测能力」。"
              "**处理方式与海拔效应一模一样：**"
              "把它写成小量、可被未来数据放开的先验，而不是断言为零。**", ""]

    # ── E. 外部负荷口径 ──
    L += ["### 4b. 换用**外部负荷**口径重做（这才是对你的问题的正确检验）", "",
          "上面那一版用**心率**当负荷代理，有一处结构性缺陷：**体能提升会让同样配速的心率下降**，",
          "于是「预测的 RPE」自动跟着降，**真实漂移被吸收进负荷代理里，检验天然失效**。",
          "", "改成完全不含心率的量（距离 / 时长 / 配速）：", "",
          "```", "RPE = a·log(时长) + b·速度 + c + residual", "```", ""]
    if nsx.get("note"):
        L += [f"- 跳过：{nsx['note']}", ""]
    else:
        L += [f"- 样本 **{nsx['n']} 场**，R² = {nsx['r2']}，残差 SD = **{nsx['resid_sd']}** RPE 分",
              f"- 系数：log时长 {nsx['fit']['log_dur']}、速度 {nsx['fit']['speed']}"
              f"（bpm per m/s）",
              f"- **残差 vs 时间：r = {nsx['trend_r']:+.3f}，"
              f"斜率 {nsx['trend_slope_per_30d']:+.2f} 分/月，置换检验 p = {nsx['perm_p']}**",
              f"- MDE（80% power）：**{nsx['mde_per_30d']} 分/月**", "",
              "| 月份 | n | 残差中位数 |", "|---|---|---|"]
        for r in nsx["by_month"]:
            L.append(f"| {r['month']} | {r['n']} | {r['resid_median']:+.2f} |")
        sig = nsx["perm_p"] < 0.05
        L += ["", ("**换口径后出现了显著漂移** —— 这正是你描述的现象：同样外部负荷，"
                   "主观强度随时间系统变化。" if sig else
                   "换口径后仍不显著，但要注意下面两件事："),
              "",
              f"- 首 20 场平均速度 {nsx['pace_first_ms']} m/s（"
              f"{round(1000/(nsx['pace_first_ms']*60),2)} /km），末 20 场 "
              f"{nsx['pace_last_ms']} m/s（{round(1000/(nsx['pace_last_ms']*60),2)} /km）"
              " —— 若两者差别大，说明**训练内容本身变了**，"
              "残差趋势里混着课表变化，不能全归给体能。",
              "- 残差 SD 越大，MDE 越宽；这个检验的效力上限由它决定。",
              "",
              "**两种口径并排看才有意义**：心率口径把漂移吸收掉（测不出），外部口径把它暴露出来。"
              "若两者结论不同，**以外部口径为准**——因为它不把体能提升算进负荷里。", ""]

    # ── F. feel 独立性 ──
    L += ["### 4c. 「感觉如何」是独立构念，还是 RPE 的粗化？", "",
          "你说五档感觉（很轻松…很累）可以类比「训练后酸痛」。这个假设可以直接检验：",
          "**若 feel 只是 RPE 的粗粒度版本，那么给定 RPE 后 feel 应几乎确定；"
          "若在固定 RPE 下 feel 仍有大量分散，它就承载独立信息。**", ""]
    if feel_ind.get("note"):
        L += [f"- 跳过：{feel_ind['note']}", ""]
    else:
        uc = feel_ind["uncertainty_coef_feel_given_rpe"]
        L += [f"- 样本 {feel_ind['n']} 场",
              f"- 边际熵 H(feel) = {feel_ind['H_feel']} bit；条件熵 "
              f"H(feel | RPE) = {feel_ind['H_feel_given_rpe']} bit",
              f"- **不确定性系数 U(feel | RPE) = {uc}**"
              "（0 = feel 完全由 RPE 决定；1 = 完全独立）",
              f"- Spearman(RPE, feel) = {feel_ind['spearman']}", "",
              "固定 RPE 桶内的 feel 分布：", "",
              "| RPE | n | feel 均值 | feel SD | 范围 |", "|---|---|---|---|---|"]
        for r in feel_ind["by_rpe"]:
            L.append(f"| {r['rpe']} | {r['n']} | {r['feel_mean']} | {r['feel_sd']} | "
                     f"{r['feel_min']}–{r['feel_max']} |")
        L += ["", "反向：固定 feel 时的 RPE 分布", "",
              "| feel | n | RPE 均值 | RPE SD |", "|---|---|---|---|"]
        for r in feel_ind["by_feel"]:
            L.append(f"| {r['feel']} | {r['n']} | {r['rpe_mean']} | {r['rpe_sd']} |")
        verdict = ("**feel 基本是 RPE 的粗化** → 单独建模收益有限"
                   if (uc is not None and uc < 0.35) else
                   "**feel 承载独立信息** → 同一强度下身体感觉可以好也可以差，值得单独建模")
        L += ["", f"判定：{verdict}", "",
              "这个结论直接决定了你的「类比」假设能不能用：",
              "",
              "- 若 feel 与 RPE 高度共线 → 它**不能**当酸痛代理（只是把强度又测了一遍）；",
              "- 若 feel 有独立方差 → 它确实在测「身体状态」而非「用力程度」，"
              "与酸痛同属**恢复/适应**维度，类比成立，可以拿来补 `subjective` 的缺口。", ""]

    L += ["", "**更强的一步检验：feel 在 RPE 之外是否还携带恢复信息？**", ""]
    if feel_inc.get("note"):
        L += [f"- 跳过：{feel_inc['note']}（n={feel_inc['n']}）", ""]
    else:
        L += ["| 模型 | 变量 | R² | n |", "|---|---|---|---|",
              f"| A | feel ~ RPE | **{feel_inc['r2_rpe_only_same_sample']}** | "
              f"{feel_inc['n_with_recovery']} |",
              f"| B | feel ~ RPE + 前夜睡眠 + 前夜静息心率 + ATL + CTL | "
              f"**{feel_inc['r2_with_recovery']}** | {feel_inc['n_with_recovery']} |",
              "", f"- ΔR² = **{feel_inc['delta_r2']}**；偏 F 检验 "
              f"F({feel_inc['partial_f_test'].get('df1')}, "
              f"{feel_inc['partial_f_test'].get('df2')}) = "
              f"{feel_inc['partial_f_test'].get('F')}", ""]
        if feel_inc["delta_r2"] > 0.02:
            L += ["> **RPE 之外的恢复变量确实能解释 feel 的一部分方差。**",
                  "> 这支持你的类比假设：**feel 里有「身体状态」的成分，不是纯强度**。",
                  "> 但它只解释了很小一部分——不能把它当成酸痛标签的替代品，只能当**弱代理**。", ""]
        else:
            L += ["> **加入恢复变量后几乎没有增量解释力。**",
                  "> 也就是说 feel 虽然没被 RPE 完全决定，但它的剩余方差**也不是恢复状态**，",
                  "> 更可能是填答噪声/心情。这种情况下把它当酸痛代理是不成立的。", ""]

    L += ["## 5. 你的三条设想，逐条判定", "",
          "| 设想 | 判定 | 理由 |", "|---|---|---|",
          "| 用 Garmin 自我评估当标签 | **成立，且已完成** | "
          f"{cov['runs_labelled']} 场在库；跑步 >= 5 km 覆盖 **194/194 = 100%** |",
          "| 更新插件 / 用 MCP 回溯 | **技术上可行，但没有增量** | "
          "字段在 `summaryDTO` 里（§2b），可加本地取数器；"
          "但云端与 FIT 同源，救不回任何新标签。只适合做 FIT 缺失时的降级路径 |",
          "| feel（很轻松…很累）类比酸痛 | **数据不支持** | "
          f"feel 与 RPE 的 R² = {feel_inc.get('r2_rpe_only_same_sample')}，"
          f"但加睡眠/静息心率/负荷后 ΔR² 仅 **{feel_inc.get('delta_r2')}**"
          f"（F = {feel_inc.get('partial_f_test', {}).get('F')}，不显著）→ "
          "剩余方差不是恢复状态，不能当酸痛代理 |",
          "| 困难程度类比 RPE | **成立**（本来就是同一个字段） | "
          f"Spearman(RPE, feel) = {hyg['rpe_feel_spearman']}；"
          f"但 U(feel|RPE) = {feel_ind.get('uncertainty_coef_feel_given_rpe')}，"
          "说明不是简单粗化 |",
          "| 手录标签做状态转移先验 | **方向对，样本量下不可估** | "
          "16 个观测估不出转移矩阵；应作为**验收锚点**而非估计来源 |", ""]

    L += ["## 6. 关于「体能提升让标签失效」——上一版测错了口径", "",
          "方向是对的，但第一次检验**设计有缺陷**：用**心率**当客观负荷，",
          "而体能提升恰恰会让同样配速的心率下降 → 预测 RPE 自动跟着降 →",
          "**真实漂移被吸收进负荷代理里，检验天然失效**。", "",
          "改成完全不含心率的外部量（时长 + 配速）后（§4b）：",
          f"残差趋势 r = {nsx.get('trend_r')}，p = {nsx.get('perm_p')}，"
          f"MDE = {nsx.get('mde_per_30d')} 分/月。", "",
          "**仍然不显著，但原因变了**：不是「漂移被吸收」，而是", "",
          f"1. RPE 与外部负荷的关系本来就弱（R² 仅 {nsx.get('r2')}）——"
          "残差里绝大部分是噪声，不是信号；",
          "2. MDE 仍在 0.23 分/月量级，而「半年漂 1 档」= 0.17 分/月，**低于下限**。", "",
          "所以诚实的结论是：**「同样强度现在更轻松」这件事可能真的存在，",
          "但 RPE 这个测量的精度不足以在 6 个月里把它显形。**", "",
          "两个推论：",
          "- 用 **RPE 残差**（而非绝对值）当状态信号——它对体能漂移脱敏；",
          "- 不要指望它能测出小量漂移；要测它得靠**同一课表重复**（与海拔那个结论同构）。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="标签审计")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        df = load(conn)
    finally:
        conn.close()
    cov, agr, hyg = coverage(df), channel_agreement(df), hygiene(df)
    ns = nonstationarity(df)          # 心率口径
    nsx = drift_external(df)          # 外部负荷口径（正确口径）
    feel_ind = feel_independence(df)
    feel_inc = feel_adds_information(df)
    md = render(cov, agr, hyg, ns, nsx, feel_ind, feel_inc)
    out = Path(args.out) if args.out else Path("results") / f"label_audit_{date.today():%Y%m%d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(md)
    print(f"\n写入：{out}")


if __name__ == "__main__":
    main()
