"""G11 阈值校准与「残差是否只是噪声」的置换检验。

结论（2026-11-16，194 场）：
  - 阈值 ±1.5 命中 39.6%（太密，等于天天报警）；±2.2（≈p85）命中 ~15%
  - 置换检验 p < 0.001：残差有真实时序结构，不是白噪声
  - 命中呈 2–10 天的连续段，两段落在 8 月高温期与石家庄外出期

用法：python -m scripts.calibrate_g11
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import db as dbmod                 # noqa: E402
from core import rpe_residual as R          # noqa: E402
from core.config import load_config         # noqa: E402

FAR_FUTURE = "2099-12-31"


def residuals(conn, before_day: str = FAR_FUTURE):
    """全样本拟合，返回 (残差数组, 日期列表, 残差 SD)。

    **只用可用档位（RPE 2–9）打分**，与 `core.rpe_residual.recent` 同口径：
    端点（1/10）是类别，把它们混进滚动均值会把命中率推到 45%（见 docs §5）。
    """
    cfg = {"training_forecast": dict(R.DEFAULTS)}
    m = R.fit(conn, cfg, before_day)
    if m is None:
        raise SystemExit("样本不足，无法拟合")
    alls = R._usable(R._sessions(conn, None, before_day), cfg)
    f = R._features(alls, m["hr_rest"], m["hr_max"])
    X = np.column_stack([f[k] for k in R.FEATURES] + [np.ones(len(alls))])
    y = np.array([s["rpe"] for s in alls], float)
    return y - X @ m["beta"], [s["d"] for s in alls], m["sd"]


def main() -> None:
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        resid, dates, sd = residuals(conn)
    finally:
        conn.close()
    w = int(cfg["training_forecast"].get("rpe_residual_window", 3))
    roll = np.convolve(resid, np.ones(w) / w, mode="valid")
    print(f"n={len(resid)}  残差 SD={sd:.2f}  滚动 {w} 场")

    print("")
    print("|mean| 分位数:")
    for q in (0.5, 0.75, 0.8, 0.85, 0.9, 0.95):
        print(f"  p{int(q*100):02d} = {np.quantile(np.abs(roll), q):.2f}")

    print("")
    print("阈值 -> 命中率:")
    for thr in (1.5, 2.0, 2.2, 2.5):
        print(f"  {thr:>4} -> {100 * np.mean(np.abs(roll) > thr):5.1f}%")

    thr = float(cfg["training_forecast"].get("rpe_residual_high", 2.2))
    obs = float(np.mean(np.abs(roll) > thr))
    rng = np.random.default_rng(7)
    null = np.array([
        np.mean(np.abs(np.convolve(rng.permutation(resid),
                                   np.ones(w) / w, mode="valid")) > thr)
        for _ in range(4000)
    ])
    p = float((null >= obs).mean())
    print("")
    print(f"置换检验（阈值 {thr}）：实测 {obs:.3f}  vs  零分布均值 {null.mean():.3f}"
          f"（p95 {np.quantile(null, 0.95):.3f}）")
    print(f"  p = {p:.4f}")
    print("结论：" + ("残差有真实时序结构，可作为状态信号" if p < 0.05
                     else "无法与白噪声区分——不应作为状态信号"))

    # 连续段
    hits = [d for d, r in zip(dates[w - 1:], roll) if abs(r) > thr]
    if hits:
        from datetime import date
        runs, cur = [], [hits[0]]
        for a, b in zip(hits, hits[1:]):
            if (date.fromisoformat(b) - date.fromisoformat(a)).days <= 2:
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        print("")
        print(f"命中 {len(hits)} 天，组成 {len(runs)} 个连续段：")
        for r in runs:
            print(f"  {r[0]} ~ {r[-1]}  ({len(r)} 天)")


if __name__ == "__main__":
    main()
