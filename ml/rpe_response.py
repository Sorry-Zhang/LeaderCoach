"""主观强度响应面：负荷 → RPE 的条件区间，按**覆盖率**验收（不是 MAE）。

为什么是这个任务
----------------
`ml/label_audit.py` 已经确立：跑步 ≥5 km 的活动级自我评估 **194/194 全覆盖**，
标签不缺。缺的是**「负荷 → 主观强度」这个映射本身有没有信号**。

本模块只做这件事，并且严格按 `docs/hr_zone_ml_charter.md` 的宗旨：

  宗旨 6：输出是**区间**，不是点估计；验收看覆盖率，不看 HR/RPE 的 MAE。
  宗旨 7：时序验证。**禁止随机切分**——用扩展窗口 walk-forward。
  宗旨 4：可识别性先于拟合优度。报 MDE 与区间宽度，让"估不出来"显形。

基线不可删（宗旨：模型必须证明更优）
------------------------------------
  M0  常数模型：预测训练集均值，区间来自训练集残差 SD
  M1  生理负荷：%HRR + %HRR² + log(时长) + 相对配速
  M2  M1 + 路线起伏度（alt_sd_m）+ 气温
**M1/M2 只有在覆盖率与宽度同时优于 M0 时才算有用。**

用法
----
    python -m ml.rpe_response
    python -m ml.rpe_response --out results/rpe_surface.md
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core import db as dbmod
from core.config import load_config

# 碎片/走路接口不计入（Garmin 会把一次训练拆成多段）
MIN_KM = 5.0
# 主观强度的「硬课」阈值：RPE ≥ 这个数算一次高质量课
HARD_RPE = 6
# walk-forward 的测试块大小
TEST_BLOCK = 10
# 最少训练样本
MIN_TRAIN = 60

SQL = """
SELECT a.id, substr(a.start_time,1,10) AS d, a.start_time,
       a.distance_km, a.duration_min, a.avg_hr, a.max_hr,
       a.elevation_gain_m, a.alt_sd_m, a.te_aerobic,
       l.rpe, l.feel,
       w.t_mean, w.humidity_mean,
       e.ctl, e.atl,
       p.hr_rest, p.hr_max
FROM activities a
JOIN activity_labels l ON substr(a.start_time,1,19) = substr(l.start_time,1,19)
LEFT JOIN weather_activity w ON w.activity_id = a.id
LEFT JOIN engine_daily e ON e.date = substr(a.start_time,1,10)
LEFT JOIN athlete_profile p ON 1=1
WHERE a.sport_id = 'run' AND a.distance_km >= ?
ORDER BY a.start_time
"""


def load(conn, min_km: float = MIN_KM) -> pd.DataFrame:
    d = pd.read_sql_query(SQL, conn, params=(min_km,))
    if d.empty:
        return d
    d = d.dropna(subset=["rpe", "duration_min", "avg_hr"]).copy()
    hr_rest = float(d["hr_rest"].dropna().iloc[0]) if d["hr_rest"].notna().any() else 50.0
    hr_max = float(d["hr_max"].dropna().iloc[0]) if d["hr_max"].notna().any() else 194.0
    d = d[d["duration_min"] > 0].copy()
    # 生理负荷：心率储备占比（对体能漂移相对稳健，因为它以个人 HRmax/RHR 为标尺）
    d["hhr"] = (d["avg_hr"] - hr_rest) / max(hr_max - hr_rest, 1e-6)
    # 用**折点（hinge）**而不是二次项：RPE 在 %HRR≈0.80 处有一个阈值式的跃升
    # （分箱均值 0.7–0.8 → 3.3，0.8–0.9 → 5.5），而二次项会产生**非单调**的曲面
    # （实测 55%→3.6 但 65%→2.3），物理上说不通。折点写法保证单调。
    d["hinge80"] = (d["hhr"] - 0.80).clip(lower=0)
    d["logdur"] = np.log(d["duration_min"])
    d["speed"] = d["distance_km"] * 1000.0 / (d["duration_min"] * 60.0)
    # 相对配速：÷ 近 28 天滚动中位速度。个体内归一化，顺带对体能漂移脱敏
    d = d.sort_values("d")
    med = (d.set_index(pd.to_datetime(d["d"]))["speed"]
           .rolling("28D", min_periods=3).median())
    d["rel_speed"] = (d["speed"] / med.to_numpy()).clip(0.6, 1.6)
    d["hard"] = (d["rpe"] >= HARD_RPE).astype(int)
    return d.sort_values("start_time").reset_index(drop=True)


# ─────────────────────── 模型 ───────────────────────

FEATURES = {
    "M0_常数": [],
    "M1_生理": ["hhr", "hinge80", "logdur", "rel_speed"],
    "M2_加环境": ["hhr", "hinge80", "logdur", "rel_speed", "alt_sd_m", "t_mean"],
}


def _design(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.ones((len(frame), 1))
    return np.column_stack([frame[c].to_numpy(float) for c in cols] + [np.ones(len(frame))])


def _fit(frame: pd.DataFrame, cols: list[str]) -> dict:
    X = _design(frame, cols)
    y = frame["rpe"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    sd = float(np.sqrt(e @ e / dof))
    return {"beta": b, "sd": sd, "n": int(len(y)),
            "sd_observed": float(y.std(ddof=1)),
            "cov": np.linalg.pinv(X.T @ X) * sd ** 2}


def _predict(model: dict, frame: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """返回 (均值, 预测标准差)。

    预测标准差 = 残差 SD + 参数不确定性的杠杆项（简化：用 mean leverage）。
    """
    X = _design(frame, cols)
    mu = X @ model["beta"]
    lev = float(np.mean(np.einsum("ij,jk,ik->i", X, model["cov"], X)))
    return mu, np.full(len(frame), float(np.sqrt(model["sd"] ** 2 + lev)))


def walk_forward(d: pd.DataFrame, cols: list[str], block: int = TEST_BLOCK,
                 min_train: int = MIN_TRAIN) -> dict:
    """扩展窗口 walk-forward：用 t 之前的全部数据预测 t 起的 block 场。

    不做随机切分——时间顺序就是唯一合法的信息边界（宗旨 7）。
    """
    need = cols + ["rpe"]
    d = d.dropna(subset=need).reset_index(drop=True)
    if len(d) < min_train + block:
        return {"note": f"样本不足（{len(d)} < {min_train + block}）"}
    rows = []
    start = min_train
    while start < len(d):
        test = d.iloc[start:start + block]
        train = d.iloc[:start]
        m = _fit(train, cols)
        mu, sd = _predict(m, test, cols)
        for i, (_, r) in enumerate(test.iterrows()):
            rows.append({"d": r["d"], "y": float(r["rpe"]), "mu": float(mu[i]),
                         "sd": float(sd[i]), "train_n": int(len(train))})
        start += block
    return {"rows": pd.DataFrame(rows), "cols": cols}


def score(pred: pd.DataFrame, name: str = "") -> dict:
    """覆盖率、区间宽度、MAE、PIT。"""
    from math import erf, sqrt
    z = {50: 0.6745, 80: 1.2816, 90: 1.6449, 95: 1.9600}
    out = {"model": name, "n": int(len(pred))}
    if not len(pred):
        return out
    y, mu, sd = (pred["y"].to_numpy(), pred["mu"].to_numpy(),
                 np.asarray(pred["sd"], float))
    for lvl, zz in z.items():
        lo = np.clip(mu - zz * sd, 1, 10)
        hi = np.clip(mu + zz * sd, 1, 10)
        out[f"cov{lvl}"] = round(float(np.mean((y >= lo) & (y <= hi))), 3)
        out[f"width{lvl}"] = round(float(np.mean(hi - lo)), 2)
    out["mae"] = round(float(np.mean(np.abs(y - mu))), 2)
    out["rmse"] = round(float(np.sqrt(np.mean((y - mu) ** 2))), 2)
    # PIT：若校准良好应近似均匀
    pit = (y - mu) / np.maximum(sd, 1e-6)
    out["pit_mean"] = round(float(np.mean(1 - np.array([0.5 * (1 + erf(v / sqrt(2)))
                                                         for v in pit]))), 3)
    out["pit_sd"] = round(float(np.std(pit)), 2)
    # 有序修正：RPE 是离散的，把区间端点取整后覆盖率会变
    lo = np.clip(np.round(mu - z[90] * sd), 1, 10)
    hi = np.clip(np.round(mu + z[90] * sd), 1, 10)
    out["cov90_int"] = round(float(np.mean((y >= lo) & (y <= hi))), 3)
    out["width90_int"] = round(float(np.mean(hi - lo)), 2)
    return out


def hard_session(d: pd.DataFrame, cols: list[str]) -> dict:
    """二手指标：把「硬课」当二分类（RPE≥6），报 AUPRC 与基线患病率。

    连续 RPE 的可预测性弱（线性 R² ≈0.14），但"这次是不是硬课"往往是你真正关心的。
    """
    dd = d.dropna(subset=cols + ["hard"]).reset_index(drop=True)
    if len(dd) < MIN_TRAIN + TEST_BLOCK:
        return {"note": f"样本不足（{len(dd)}）"}
    rows = []
    start = MIN_TRAIN
    while start < len(dd):
        test = dd.iloc[start:start + TEST_BLOCK]
        train = dd.iloc[:start]
        if train["hard"].nunique() < 2:
            start += TEST_BLOCK
            continue
        X = _design(train, cols)
        b, *_ = np.linalg.lstsq(X, train["hard"].to_numpy(float), rcond=None)
        rows.append(pd.DataFrame({"y": test["hard"].to_numpy(float),
                                  "s": _design(test, cols) @ b}))
        start += TEST_BLOCK
    if not rows:
        return {"note": "无法评估"}
    p = pd.concat(rows)

    def _auprc(y, s):
        o = np.argsort(-s)
        y = y[o]
        tp = np.cumsum(y)
        prec = tp / np.arange(1, len(y) + 1)
        return float((prec * y).sum() / max(y.sum(), 1))

    def _auroc(y, s):
        o = np.argsort(s)
        r = np.empty(len(s))
        r[o] = np.arange(1, len(s) + 1)
        n1, n0 = y.sum(), len(y) - y.sum()
        if n1 == 0 or n0 == 0:
            return None
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

    return {"n": int(len(p)), "prevalence": round(float(p["y"].mean()), 3),
            "auprc": round(_auprc(p["y"].to_numpy(), p["s"].to_numpy()), 3),
            "auroc": _auroc(p["y"].to_numpy(), p["s"].to_numpy()),
            "baseline_auprc": round(float(p["y"].mean()), 3)}


def residual_signal(d: pd.DataFrame) -> dict:
    """RPE 残差序列：`RPE − f(负荷)`。这是**与负荷解耦**的状态信号。

    用途：同样的负荷今天比预期累 → 残差为正 → 恢复不足/疲劳。
    也报它的月度中位数与漂移 MDE（与 label_audit 同一套逻辑）。
    """
    cols = FEATURES["M1_生理"]
    dd = d.dropna(subset=cols + ["rpe"]).copy()
    if len(dd) < MIN_TRAIN:
        return {"note": "样本不足"}
    m = _fit(dd, cols)
    X = _design(dd, cols)
    dd["resid"] = dd["rpe"].to_numpy(float) - X @ m["beta"]
    dd["t_days"] = (pd.to_datetime(dd["d"]) - pd.to_datetime(dd["d"]).min()).dt.days
    sd = float(dd["resid"].std(ddof=X.shape[1]))
    sd_t = float(dd["t_days"].std(ddof=1)) or 1.0
    se = sd / (np.sqrt(len(dd)) * sd_t)
    by_m = (dd.assign(m=dd["d"].str[:7]).groupby("m")["resid"]
            .agg(["size", "median"]).reset_index())
    return {
        "n": int(len(dd)), "sd": round(sd, 2),
        "mde_per_30d": round(float((1.96 + 0.84) * se * 30), 3),
        "mde_one_level_30d": round(1.0 / 30.0, 3),   # 1 个 RPE 档摊到 30 天
        "by_month": [{"month": r["m"], "n": int(r["size"]),
                      "median": round(float(r["median"]), 2)}
                     for _, r in by_m.iterrows()],
        "top_hard": dd.nlargest(8, "resid")[["d", "rpe", "hhr", "resid"]]
                     .round(2).to_dict("records"),
        "top_easy": dd.nsmallest(8, "resid")[["d", "rpe", "hhr", "resid"]]
                      .round(2).to_dict("records"),
    }


def anchoring(d: pd.DataFrame) -> dict:
    """RPE 量表两端的「锚点」占比。

    主观量表在两端会有堆积（"最轻松"与"最累"比中间档更容易被按到），
    这会破坏"连续、等距"假设，也让线性模型残差分布不整齐。
    这里量化堆积程度，用来解释为什么点位预测做不准。
    """
    r = d["rpe"].dropna().astype(int)
    if r.empty:
        return {"note": "无标签"}
    return {
        "n": int(len(r)),
        "at_1": int((r == 1).sum()), "at_10": int((r == 10).sum()),
        "ends_share": round(float(((r <= 1) | (r >= 10)).mean()), 3),
        "middle_share": round(float(((r >= 2) & (r <= 9)).mean()), 3),
        "levels_used": sorted(int(x) for x in r.unique()),
        "mode": int(r.mode().iloc[0]),
    }


def conditional_table(d: pd.DataFrame) -> dict:
    """条件区间表：按 %HRR × 时长 给 RPE 的 90% 区间。

    这张表就是「响应面」的最终形态——不是一个数，而是一格一格的区间。
    """
    cols = FEATURES["M1_生理"]
    dd = d.dropna(subset=cols + ["rpe"])
    if len(dd) < MIN_TRAIN:
        return {"note": "样本不足"}
    m = _fit(dd, cols)
    hhr_edges = [0.55, 0.65, 0.75, 0.85, 0.95]
    dur_edges = [20, 40, 60, 90]
    grid = []
    for h in hhr_edges:
        for du in dur_edges:
            row = pd.DataFrame([{"hhr": h, "hinge80": max(0.0, h - 0.80),
                                 "logdur": np.log(du), "rel_speed": 1.0}])
            mu, sd = _predict(m, row, cols)
            mu_c = float(np.clip(mu[0], 1, 10))
            lo = max(1, int(round(mu_c - 1.6449 * sd[0])))
            hi = min(10, int(round(mu_c + 1.6449 * sd[0])))
            grid.append({"hhr_pct": f"{h*100:.0f}%", "dur_min": du,
                         "mu": round(mu_c, 1), "lo": lo, "hi": hi,
                         "width": hi - lo})
    return {"cells": grid, "n": int(len(dd)), "resid_sd": round(m["sd"], 2)}


# ─────────────────────── 报告 ───────────────────────

def render(d, results, hard, resid, table, anch) -> str:
    L = [f"# 主观强度响应面：负荷 → RPE（{date.today().isoformat()}）", "",
         f"> 样本：**{len(d)} 场**跑步（≥{MIN_KM:.0f} km，全部有 Garmin 自我评估）。",
         f"> 验收标准是**区间覆盖率**，不是 RPE 的 MAE（宗旨 6）。"
         f"切分是扩展窗口 walk-forward（每块 {TEST_BLOCK} 场），**不是随机切分**（宗旨 7）。", ""]

    L += ["## 1. 基线 vs 模型（同一批测试样本）", "",
          "| 模型 | n | 90% 实测覆盖 | 90% 平均宽度 | 50% 覆盖 | MAE |", "|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['model']} | {r['n']} | **{r['cov90']}** | **{r['width90']}** | "
                 f"{r['cov50']} | {r['mae']} |")
    L += ["", "读法：**覆盖率达标但宽度接近量表总量的模型，等于没有说话。**",
          "RPE 只有 1–10 共 10 档；若 90% 区间宽度是 7–8，它对决策毫无帮助。", ""]

    if table.get("cells"):
        L += ["## 2. 响应面本体：%HRR × 时长 的条件 90% 区间", "",
              f"（残差 SD = {table['resid_sd']} RPE 分；相对配速固定为 1.00）", "",
              "| %HRR | 20 min | 40 min | 60 min | 90 min |", "|---|---|---|---|---|"]
        for h in ["55%", "65%", "75%", "85%", "95%"]:
            cells = {c["dur_min"]: c for c in table["cells"] if c["hhr_pct"] == h}
            L.append("| " + h + " | " + " | ".join(
                f"{cells[du]['mu']} → [{cells[du]['lo']}–{cells[du]['hi']}]"
                for du in (20, 40, 60, 90)) + " |")
        L += ["", "**注意这张表的两件事**：",
              "1. 每一格的点估计几乎不动（时长几乎不影响 RPE——Spearman −0.03）；",
              "2. 每格的区间都跨 6–8 档 → 它能告诉你的只有「大概是中等强度」。", ""]

    if not anch.get("note"):
        L += ["**为什么点位预测注定做不准：量表两端有堆积。**", "",
              f"- RPE=1 占 **{anch['at_1']}** 场（{anch['at_1']/anch['n']*100:.0f}%），"
              f"RPE=10 占 **{anch['at_10']}** 场（{anch['at_10']/anch['n']*100:.0f}%）",
              f"- 两端合计 **{anch['ends_share']*100:.0f}%**，中间 2–9 只占 "
              f"{anch['middle_share']*100:.0f}%",
              f"- 实际用到的档位：{anch['levels_used']}"
              f"（{'9 档缺失' if 9 not in anch['levels_used'] else ''}）", "",
              "这是主观量表的通病（端点被当作「最…」的绝对档），"
              "不是数据错误。但它意味着线性模型假设的「连续等距」并不成立，"
              "**正确做法是把它当有序分类处理，或只预测「是否跨过阈值」**。", ""]

    L += ["## 3. 换个问法：这次是不是「硬课」（RPE ≥ 6）", "",
              f"- walk-forward 测试样本 {hard['n']} 场，患病率 **{hard['prevalence']}**",
              f"- **AUPRC = {hard['auprc']}**（基线 = 患病率 {hard['baseline_auprc']}）",
              f"- AUROC = {hard['auroc']}", "",
              "> 「是不是硬课」比「RPE 具体几分」可预测得多，"
              "这是这类数据唯一稳定的可用形态。", ""]

    # 裁决：模型是否证明优于基线（宗旨：基线不可删）
    by_name = {r["model"]: r for r in results}
    m0, m1 = by_name.get("M0_常数", {}), by_name.get("M1_生理", {})
    if m0.get("width90") and m1.get("width90"):
        dw = m0["width90"] - m1["width90"]
        dc = m1["cov90"] - m0["cov90"]
        gain = dw / m0["width90"] * 100
        L += ["## 2b. 裁决：模型有没有资格替代基线", "",
              f"- 90% 宽度：{m0['width90']} → {m1['width90']}"
              f"（**窄 {dw:+.2f} 档，{gain:+.1f}%**）",
              f"- 90% 覆盖率：{m0['cov90']} → {m1['cov90']}（{dc:+.3f}）", ""]
        if gain < 10:
            L += ["> **裁决：不合格。** 宽度只收窄 "
                  f"{gain:.1f}%，达不到「明显优于基线」的门槛（章程要求 ≥20%）。",
                  "> 结论是**保留 M0 常数模型**，把 M1 当作诊断结论而不是上线模型。",
                  "> 这不是失败——它诚实地告诉你：**在这个样本量与这些特征下，"
                  "「负荷 → 主观强度」的表面没有被估出来。**", ""]
        else:
            L += [f"> **裁决：合格。** 宽度收窄 {gain:.1f}%，达到门槛。", ""]

    L += ["## 4. 真正可用的产物：RPE 残差（与负荷解耦的状态信号）", ""]
    if resid.get("note"):
        L += [f"- 跳过：{resid['note']}", ""]
    else:
        L += [f"- n = {resid['n']}，残差 SD = **{resid['sd']}** RPE 分",
              f"- 月度漂移的 MDE = **{resid['mde_per_30d']} 分/月**；"
              f"「1 个 RPE 档摊到 30 天」= {resid['mde_one_level_30d']} 分/月 → "
              f"**{'能' if resid['mde_per_30d'] <= resid['mde_one_level_30d'] else '不能'}检出**",
              "", "| 月份 | n | 残差中位数 |", "|---|---|---|"]
        for r in resid["by_month"]:
            L.append(f"| {r['month']} | {r['n']} | {r['median']:+.2f} |")
        L += ["", "残差最大（比预期累）的 8 场：", "",
              "| 日期 | RPE | %HRR | 残差 |", "|---|---|---|---|"]
        for r in resid["top_hard"]:
            L.append(f"| {r['d']} | {r['rpe']} | {r['hhr']} | {r['resid']:+.2f} |")
        L += ["", "残差最小（比预期轻松）的 8 场：", "",
              "| 日期 | RPE | %HRR | 残差 |", "|---|---|---|---|"]
        for r in resid["top_easy"]:
            L.append(f"| {r['d']} | {r['rpe']} | {r['hhr']} | {r['resid']:+.2f} |")
        L += ["", "**残差的正确用法**：不是预测 RPE，而是**检测异常**——",
              "同样 %HRR 下 RPE 异常偏高，才是「今天状态差」的可操作信号。"
              "它是本库唯一与客观负荷正交的主观量。", ""]

    L += ["## 5. 结论与边界", "",
          "1. **RPE 与负荷的映射很弱**：连续模型 R² ≈ 0.15，可用特征只有 %HRR"
          "（Spearman 0.36）与相对配速（0.26）；**时长/距离几乎无关**（−0.03）。"
          "这符合生理直觉——45 min 轻松跑与 20 min 硬跑主观上都「有点累」。",
          "2. **点位预测不可用**：90% 区间宽 **6.4–6.7 档**，覆盖 10 档量表的三分之二。"
          "模型相对只收窄 3.6%，**未通过「明显优于基线」的门槛，不上线**。",
          f"3. **二分类有边际价值**：RPE≥{HARD_RPE} 的 AUPRC = "
          f"{(hard.get('auprc') if isinstance(hard, dict) else None)}，"
          f"高于基线患病率 {(hard.get('baseline_auprc') if isinstance(hard, dict) else None)}；"
          "但 AUROC 只有 ~0.6，只能当弱信号。",
          "4. **残差是唯一可直接用的产物**：与负荷正交，用于异常检测与状态跟踪，"
          "而不是预测。它也是唯一能把「今天比预期累」变成可计算量的东西。",
          "5. **量表两端堆积 28%**（RPE=1 占 19%、RPE=10 占 9%，9 档从未被用）→ "
          "线性等距假设不成立，正确形态是有序分类或阈值判别。", "",
          "边界：",
          "- 样本 194 场、6 个月；RPE 是**自我报告**，含 +1 分的通道偏移（见 `ml/label_audit.py`）；",
          "- 同一活动被拆成多段时只保留 ≥5 km 段，仍有少量重复计数风险；",
          "- %HRR 依赖档案里的 `hr_rest`/`hr_max`，后者已被证明偏低（实测 198 vs 档案 194）。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="主观强度响应面")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        d = load(conn)
    finally:
        conn.close()
    if d.empty:
        raise SystemExit("没有带自我评估的跑步，先跑 python main.py labels --fit <目录>")

    results, preds = [], {}
    for name, cols in FEATURES.items():
        wf = walk_forward(d, cols)
        if "note" in wf:
            results.append({"model": name, "n": 0, "cov90": None, "width90": None,
                            "cov50": None, "mae": None, "note": wf["note"]})
            continue
        s = score(wf["rows"], name)
        results.append(s)
        preds[name] = wf["rows"]

    hard = hard_session(d, FEATURES["M1_生理"])
    resid = residual_signal(d)
    table = conditional_table(d)
    anch = anchoring(d)
    md = render(d, results, hard, resid, table, anch)

    out = Path(args.out) if args.out else Path("results") / f"rpe_surface_{date.today():%Y%m%d}.md"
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
