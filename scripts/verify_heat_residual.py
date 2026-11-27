"""验证假设：8 月那段「主观强度异常偏高」是高温造成的吗？

背景
----
`docs/g11_rpe_residual.md` §5.3 记录了 G11 在 8 月有 4 段连续命中（最长 08-19~08-24，7 天）。
当时的猜测是：**热环境下同样 %HRR 对应的核心温更高 → 主观更累**，
即残差里有一块是可解释的环境项，应该扣掉，而不是算成"状态差"。

如果这个假设成立，那么：
  ① 把气温/露点加进残差模型后，气温的系数应显著为正；
  ② 8 月的残差应整体向 0 收缩；
  ③ 而且——这是关键——**在太原内部（不跨地点）也应成立**。
     否则只是"8 月＝石家庄"这个地点哑变量在起作用。

预先登记的判据（先写死，再看数据）
----------------------------------
- 主检验：残差 ~ t_mean，全样本
- 关键检验：残差 ~ t_mean，**只用太原**（海拔恒定，气温才有方差）
- 判据：|t| ≥ 2 且符号为正 → 支持"环境项"假设；否则不能归因于高温

**重要更正（2026-11-16）**：初版用「同气温下外出期反而更轻松」作为反证，
这个比较**被海拔混杂**——石家庄 81 m 的 PIO2 比太原 835 m 高 9.1%，
缺氧更少本身就让人觉得轻松。所以：
  - 跨地点的比较**不能**用来否定温度效应（两者完全共线于"这次外出"）
  - 能用的干净检验只有「太原内部」——那里海拔 SD 只有 13.4 m，PIO2 变化 0.7%
  - 跨地点的差只能说明"方向与 PIO2 假设相容"，不能当证据

三个暴露量都试：活动时段气温、体感温度、露点；并补 PIO2。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core import db as dbmod
from core import rpe_residual as R
from core.config import load_config

SQL = """
SELECT a.id, substr(a.start_time,1,10) AS d, a.distance_km, a.duration_min, a.avg_hr,
       l.rpe, w.t_mean, w.apparent_mean, w.dew_at_start AS dew_point,
       w.humidity_mean,
       a.alt_mean_m, p.hr_rest, p.hr_max
FROM activities a
JOIN activity_labels l ON substr(a.start_time,1,19) = substr(l.start_time,1,19)
LEFT JOIN weather_activity w ON w.activity_id = a.id
LEFT JOIN athlete_profile p ON 1=1
WHERE a.sport_id='run' AND a.distance_km >= 5
ORDER BY a.start_time
"""


def build(conn, ref_alt: float = 835.0) -> pd.DataFrame:
    d = pd.read_sql_query(SQL, conn)
    hr_rest = float(d["hr_rest"].dropna().iloc[0])
    hr_max = float(d["hr_max"].dropna().iloc[0])
    d["hhr"] = (d["avg_hr"] - hr_rest) / (hr_max - hr_rest)
    d["hinge80"] = (d["hhr"] - R.HINGE_AT).clip(lower=0)
    d["logdur"] = np.log(d["duration_min"])
    d["speed"] = d["distance_km"] * 1000.0 / (d["duration_min"] * 60.0)
    # 与 core/rpe_residual 同口径的 28 天滚动中位
    d = d.sort_values("d").reset_index(drop=True)
    med = (d.set_index(pd.to_datetime(d["d"]))["speed"]
           .rolling("28D", min_periods=3).median())
    d["rel_speed"] = (d["speed"] / med.to_numpy()).clip(0.6, 1.6)
    d["away"] = (d["alt_mean_m"].fillna(ref_alt) - ref_alt).abs() > 60
    return d


def residualise(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """用基线模型（不含环境项）算残差。"""
    keep = d.dropna(subset=list(R.FEATURES) + ["rpe"]).copy()
    # 与 core.rpe_residual 一致：端点（1/10）不参与拟合，也不参与打分
    cfg = {"training_forecast": dict(R.DEFAULTS)}
    if R._opt(cfg, "rpe_residual_exclude_ends"):
        keep = keep[(keep["rpe"] >= R.RPE_USABLE_LO) & (keep["rpe"] <= R.RPE_USABLE_HI)].copy()
    X = np.column_stack([keep[k].to_numpy(float) for k in R.FEATURES]
                        + [np.ones(len(keep))])
    y = keep["rpe"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    keep["resid"] = e
    return keep, {"beta": b, "sd": float(np.sqrt(e @ e / dof)), "n": int(len(y))}


def ols_cluster(frame: pd.DataFrame, ycol: str, xcol: str,
                group_col: str | None = None) -> dict:
    """单变量回归 + （可选）按组聚类稳健标准误。

    同一段时期的残差彼此相关，按「月份+地点」聚类，避免把时间自相关当成精度。
    """
    f = frame.dropna(subset=[ycol, xcol]).copy()
    if len(f) < 20:
        return {"note": f"样本不足 n={len(f)}"}
    X = np.column_stack([f[xcol].to_numpy(float), np.ones(len(f))])
    y = f[ycol].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    if group_col and group_col in f.columns and f[group_col].nunique() > 1:
        meat = np.zeros((2, 2))
        for _, g in f.groupby(group_col):
            s = X[g.index.map(lambda i: f.index.get_loc(i))].T @ u[g.index.map(
                lambda i: f.index.get_loc(i))]
            meat += np.outer(s, s)
        G = f[group_col].nunique()
        adj = G / max(G - 1, 1) * (len(f) - 1) / max(len(f) - 2, 1)
        cov = adj * XtXi @ meat @ XtXi
    else:
        cov = (u @ u / max(len(f) - 2, 1)) * XtXi
    se = float(np.sqrt(cov[0, 0]))
    return {"coef": round(float(b[0]), 3), "se": round(se, 3),
            "t": round(float(b[0] / se), 2) if se > 0 else None,
            "n": int(len(f)), "sd": round(float(u.std(ddof=2)), 2)}


def multi(d: pd.DataFrame, cols: list[str]) -> dict:
    """把环境项加进完整模型，看残差 SD 与各系数。"""
    keep = d.dropna(subset=list(R.FEATURES) + cols + ["rpe"]).copy()
    X = np.column_stack([keep[k].to_numpy(float) for k in R.FEATURES]
                        + [keep[c].to_numpy(float) for c in cols]
                        + [np.ones(len(keep))])
    y = keep["rpe"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    dof = max(len(y) - X.shape[1], 1)
    sd = float(np.sqrt(e @ e / dof))
    names = list(R.FEATURES) + cols + ["const"]
    return {"n": int(len(y)), "sd": round(sd, 3),
            "terms": [{"name": n, "coef": round(float(c), 3)}
                      for n, c in zip(names, b)],
            "resid": pd.Series(e, index=keep.index)}


def month_shrink(d: pd.DataFrame, env_col: str) -> list[dict]:
    """加环境项后，各月残差中位数的变化（关心的是 8 月是否向 0 收缩）。"""
    base = d.dropna(subset=[env_col]).copy()
    r0 = base.groupby(base["d"].str[:7])["resid"].median()
    m2 = multi(base, [env_col])
    sub = base.loc[m2["resid"].index]
    r1 = pd.Series(m2["resid"].to_numpy(), index=sub["d"].str[:7].to_numpy()).groupby(level=0).median()
    out = []
    for m in sorted(set(r0.index) | set(r1.index)):
        out.append({"month": m,
                    "baseline": round(float(r0.get(m, float("nan"))), 2),
                    "with_env": round(float(r1.get(m, float("nan"))), 2)})
    return out


def main() -> None:
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        d = build(conn)
    finally:
        conn.close()
    keep, model = residualise(d)
    keep["month"] = keep["d"].str[:7]
    keep["period"] = np.where(keep["away"], "外出", "太原")

    print("=" * 72)
    print(f"基线残差模型：n={model['n']}，残差 SD={model['sd']:.3f}")
    print("=" * 72)

    # 0) 共线：气温与 %HRR
    w = keep.dropna(subset=["t_mean"])
    print(f"\n【0】共线检查（n={len(w)}）")
    print(f"  t_mean 与 %HRR 的 Spearman : {w['t_mean'].corr(w['hhr'], method='spearman'):+.3f}")
    print(f"  t_mean 与 残差 的 Spearman : {w['t_mean'].corr(w['resid'], method='spearman'):+.3f}")
    print(f"  气温范围 {w['t_mean'].min():.1f} ~ {w['t_mean'].max():.1f}°C，SD {w['t_mean'].std():.1f}")

    # 1) 主检验：三个暴露量 × 全样本
    print("\n【1】主检验：残差 ~ 暴露量（全样本，按 月份×地点 聚类）")
    w = w.copy()
    w["grp"] = w["month"] + "_" + w["period"]
    for col in ("t_mean", "apparent_mean", "dew_point"):
        r = ols_cluster(w, "resid", col, "grp")
        print(f"  {col:14s} β={r['coef']:+.3f}  SE={r['se']}  t={r['t']}  n={r['n']}")

    # 2) 关键检验：只用太原（排除外出期）
    print("\n【2】关键检验：只用太原（排除石家庄外出期）")
    ty = w[w["period"] == "太原"]
    for col in ("t_mean", "apparent_mean", "dew_point"):
        r = ols_cluster(ty, "resid", col, "month")
        print(f"  {col:14s} β={r['coef']:+.3f}  SE={r['se']}  t={r['t']}  n={r['n']}")

    # 2b) PIO2：跨地点唯一能拿到的线索，但不可识别（共线于"外出"）
    print("")
    print("【2b】PIO2（海拔）：方向检验，不是识别检验")
    from core.environment import pio2_rel
    w["pio2"] = [pio2_rel(h) for h in w["alt_mean_m"]]
    for c in ("pio2",):
        r = ols_cluster(w, "resid", c, "grp")
        print(f"  {c:14s} β={r['coef']:+.3f}  SE={r['se']}  t={r['t']}  n={r['n']}")
    lo_alt = w[w["alt_mean_m"] < 300]
    hi_alt = w[w["alt_mean_m"] >= 300]
    print(f"  太原: n={len(hi_alt)}  残差均值 {hi_alt['resid'].mean():+.2f}"
          f"  95%CI [{hi_alt['resid'].mean()-1.96*hi_alt['resid'].std()/np.sqrt(len(hi_alt)):+.2f},"
          f" {hi_alt['resid'].mean()+1.96*hi_alt['resid'].std()/np.sqrt(len(hi_alt)):+.2f}]")
    print(f"  外出: n={len(lo_alt)}  残差均值 {lo_alt['resid'].mean():+.2f}"
          f"  95%CI [{lo_alt['resid'].mean()-1.96*lo_alt['resid'].std()/np.sqrt(len(lo_alt)):+.2f},"
          f" {lo_alt['resid'].mean()+1.96*lo_alt['resid'].std()/np.sqrt(len(lo_alt)):+.2f}]")
    print(f"  → 方向与「PIO2 更高更轻松」相容，但 n={len(lo_alt)} 且与「外出」完全共线，**不可识别**")

    # 3) 8 月的残差到底是什么
    print("\n【3】分月残差中位数（基线 vs 加气温后）")
    shr = month_shrink(keep, "t_mean")
    print("  月份    基线   加气温")
    for row in shr:
        print(f"  {row['month']}  {row['baseline']:+.2f}  {row['with_env']:+.2f}")

    # 4) 8 月内部：外出 vs 太原
    print("\n【4】8 月内部拆分（如果高温是真的，两组都该高）")
    aug = keep[keep["month"] == "2026-08"]
    for p, g in aug.groupby("period"):
        print(f"  {p}: n={len(g)}  残差中位 {g['resid'].median():+.2f}  "
              f"气温均值 {g['t_mean'].mean():.1f}°C" if g['t_mean'].notna().any()
              else f"  {p}: n={len(g)}  残差中位 {g['resid'].median():+.2f}")

    # 5) 加项后残差 SD 的变化（环境项值不值得进模型）
    print("\n【5】环境项值不值得进模型")
    for cols in (["t_mean"], ["t_mean", "dew_point"], ["apparent_mean"]):
        m = multi(keep, cols)
        print(f"  +{'+'.join(cols):24s} n={m['n']}  残差 SD={m['sd']:.3f}"
              f"  （基线 {model['sd']:.3f}）")

    # 6) 判据裁决
    print("\n" + "=" * 72)
    r_all = ols_cluster(w, "resid", "t_mean", "grp")
    r_ty = ols_cluster(w[w["period"] == "太原"], "resid", "t_mean", "month")
    ok_all = (r_all.get("t") or 0) >= 2 and r_all["coef"] > 0
    ok_ty = (r_ty.get("t") or 0) >= 2 and r_ty["coef"] > 0
    print("裁决（预先登记）：")
    print(f"  全样本   β={r_all['coef']:+.3f} t={r_all['t']}  → {'通过' if ok_all else '不通过'}")
    print(f"  仅太原   β={r_ty['coef']:+.3f} t={r_ty['t']}  → {'通过' if ok_ty else '不通过'}")
    if ok_all and ok_ty:
        print("  结论：支持「热→主观更累」；8 月的残差应作为**环境项**扣掉。")
    elif ok_all and not ok_ty:
        print("  结论：只在含外出期时出现 → 更可能是**地点混杂**，不是纯气温。")
    else:
        print("  结论：**在太原内部测不到气温效应**（这是唯一干净的检验）。")
        print("        跨地点的差被 PIO2 混杂，不能用它否定温度，也不能用它证明温度。")
        print("        两个假设都留在「未识别」状态，不是「已否定」。")
    print("=" * 72)


if __name__ == "__main__":
    main()
