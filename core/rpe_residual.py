"""RPE 残差：把「今天比预期累多少」变成一个确定性数字。

为什么需要
----------
`ml/rpe_response.py` 的结论是：**「负荷 → RPE」的响应面估不出来**
（194 场，90% 区间宽 6.4–6.7 档，模型相对常数基线只收窄 3.6%）。
但它同时给出了唯一可用的产物：**残差**

    RPE 残差 = 实际 RPE − f(客观负荷)

残差与负荷**按构造正交**，所以它测的不是"这次有多累"，而是
**"这次比这个负荷本该有的感觉累/轻松了多少"**——这才是状态信号。

使用方法（不是预测，是检测异常）
------------------------------
- 残差显著为正 → 同样的活儿今天特别累 → 恢复不足 / 累积疲劳 / 环境不利
- 残差显著为负 → 同样负荷感觉更轻松 → 体能提升 / 状态好（信息项，不降级）

设计约束
--------
1. **不看未来**：某天的模型只用 `start_time < 该天` 的已标注活动拟合。
   这是 `docs/eval_protocol.md` 的时间边界要求，也避免"用今天后的数据判断今天"。
2. **样本不足就不说话**：可估样本 < `rpe_residual_n_min`（默认 40）时返回
   `available=False`，而不是用 5 场硬拟合一个模型。
3. **特征与 `ml/rpe_response.py` 完全一致**，否则残差不可比。那里用的是
   `%HRR + hinge80 + log(时长) + 相对配速`——注意是**折点而不是二次项**，
   因为二次项会产生非单调曲面（实测 55%→3.6 但 65%→2.3）。
4. 与 `ml/` 无依赖：`ml/` 可以 import `core`，反之不行（避免循环）。

对外接口
--------
    fit(conn, cfg, before_day)          → 模型（beta/sd/n）或 None
    recent(conn, cfg, day)              → 最近若干场的残差摘要
    explain(conn, cfg, day)             → 人类可读的一句话（给训练预测用）
"""

from __future__ import annotations

import numpy as np

# 与 ml/rpe_response.py::FEATURES["M1_生理"] 必须一致
FEATURES = ("hhr", "hinge80", "logdur", "rel_speed")
HINGE_AT = 0.80          # %HRR 的折点：实测此处 RPE 有阈值式跃升（3.3 → 5.5）
MIN_KM = 5.0             # 碎片（走路/通勤）不计入

# 量表两端是**类别**，不是区间的端点：
#   实测 RPE=10 的 18 场里 17 场（94%）%HRR < 0.85，而真正的全力应 ≥0.90；
#   平均值也只有 0.786，与 RPE<10 的 0.739 几乎无差。
# 也就是说 10 分不等于"比 9 分多一点"，而是"我按了最右边"。
# 拟合时排除两端（把 2–9 当区间尺度），残差 SD 从 2.44 降到 1.51。
RPE_USABLE_LO = 2
RPE_USABLE_HI = 9

DEFAULTS = {
    "rpe_residual_enabled": True,
    "rpe_residual_n_min": 40,        # 少于这么多已标注活动就不出结论
    "rpe_residual_window": 3,        # 用最近几场的平均残差
    # 阈值按**实测分布**定，不是拍脑袋：194 场残差（SD 2.40）的滚动 3 场均值，
    # |mean| 的 p50=1.30、p80=2.07、p90=2.44。取 2.2 ≈ p85，
    # 命中率约 15%（±1.5 时会命中 40%，那等于天天报警，没有信息量）。
    # 阈值按**剔除两端后**的实测分布定：残差 SD 1.51，
    # 滚动 3 场 |mean| 的 p85 = 1.52 → 取 1.5（实测命中 15.2%）。
    "rpe_residual_high": 1.5,        # 残差 ≥ 此值 → 主观强度异常偏高（RPE 分）
    "rpe_residual_low": -1.5,        # 残差 ≤ 此值 → 异常偏低（信息项）
    "rpe_residual_exclude_ends": True,   # 拟合时排除 RPE=1 与 RPE=10
    "rpe_residual_mode": "observe",  # observe | enforce
}


def _opt(cfg: dict, key: str):
    return (cfg.get("training_forecast") or {}).get(key, DEFAULTS[key])


def _sessions(conn, before_day: str | None, day: str) -> list[dict]:
    """取已标注的跑步场次（≥MIN_KM），并按 `day` 之前/当天切开。

    `before_day` 给定时只返回严格早于它的记录（拟合用）；
    否则返回 `day` 及之前的记录（打分用）。
    """
    sql = """
    SELECT a.id, substr(a.start_time,1,10) AS d, a.start_time,
           a.distance_km, a.duration_min, a.avg_hr, a.alt_mean_m,
           l.rpe, p.hr_rest, p.hr_max
    FROM activities a
    JOIN activity_labels l ON substr(a.start_time,1,19) = substr(l.start_time,1,19)
    LEFT JOIN athlete_profile p ON 1=1
    WHERE a.sport_id='run' AND a.distance_km >= ?
      AND substr(a.start_time,1,10) <= ?
    ORDER BY a.start_time
    """
    rows = conn.execute(sql, (MIN_KM, day)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if before_day is not None and d["d"] >= before_day:
            continue
        out.append(d)
    return out


def _rel_speed(sessions: list[dict], speeds: np.ndarray,
               window_days: int = 28, min_periods: int = 3) -> np.ndarray:
    """相对配速：本场速度 ÷ **之前 28 天**的中位速度（不含当天的未来信息）。

    与 `ml/rpe_response.py` 的 `rolling("28D", min_periods=3).median()` 同义，
    只是这里手工实现，避免 `core/` 依赖 pandas。

    不到 `min_periods` 场时返回 1.0（= 不做归一化），而不是拿全场中位数凑——
    那会引入未来信息。
    """
    from datetime import date as _date
    dates = [_date.fromisoformat(s["d"]) for s in sessions]
    out = np.ones(len(sessions), float)
    for i, di in enumerate(dates):
        lo = di - __import__("datetime").timedelta(days=window_days)
        prior = [speeds[j] for j, dj in enumerate(dates)
                 if j != i and lo <= dj <= di and dj <= di]
        if len(prior) >= min_periods:
            out[i] = speeds[i] / max(float(np.median(prior)), 1e-6)
    return np.clip(out, 0.6, 1.6)


def _features(sessions: list[dict], hr_rest: float, hr_max: float) -> dict:
    """由原始字段算出四个特征（口径与 ml/rpe_response.py 一致）。"""
    if not sessions:
        return {}
    speeds = np.array([s["distance_km"] * 1000.0 / (s["duration_min"] * 60.0)
                       for s in sessions], float)
    rel = _rel_speed(sessions, speeds)
    feats = {"hhr": [], "hinge80": [], "logdur": [], "rel_speed": []}
    for s, r in zip(sessions, rel):
        hhr = (s["avg_hr"] - hr_rest) / max(hr_max - hr_rest, 1e-6)
        feats["hhr"].append(hhr)
        feats["hinge80"].append(max(0.0, hhr - HINGE_AT))
        feats["logdur"].append(float(np.log(max(s["duration_min"], 1e-6))))
        feats["rel_speed"].append(float(r))
    return {k: np.array(v, float) for k, v in feats.items()}


def _hr_params(conn) -> tuple[float, float]:
    row = conn.execute("SELECT hr_rest, hr_max FROM athlete_profile").fetchone()
    hr_rest = float(row["hr_rest"]) if row and row["hr_rest"] else 50.0
    hr_max = float(row["hr_max"]) if row and row["hr_max"] else 194.0
    return hr_rest, hr_max


def _usable(sessions: list[dict], cfg: dict) -> list[dict]:
    """拟合用的样本：默认排除 RPE=1 / RPE=10（见 RPE_USABLE_LO/HI 的说明）。"""
    if not _opt(cfg, "rpe_residual_exclude_ends"):
        return sessions
    return [s for s in sessions
            if RPE_USABLE_LO <= int(s["rpe"]) <= RPE_USABLE_HI]


def fit(conn, cfg: dict, before_day: str) -> dict | None:
    """用 `before_day` 之前的已标注活动拟合残差模型。

    默认只用 RPE 2–9：两端是类别而非区间尺度。
    """
    all_sessions = _sessions(conn, before_day=before_day, day=before_day)
    sessions = _usable(all_sessions, cfg)
    n_min = int(_opt(cfg, "rpe_residual_n_min"))
    if len(sessions) < n_min:
        return None
    hr_rest, hr_max = _hr_params(conn)
    f = _features(sessions, hr_rest, hr_max)
    X = np.column_stack([f[k] for k in FEATURES] + [np.ones(len(sessions))])
    y = np.array([s["rpe"] for s in sessions], float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    sd = float(np.sqrt(e @ e / dof))
    alts = [s["alt_mean_m"] for s in sessions if s.get("alt_mean_m") is not None]
    return {"beta": beta, "sd": sd, "n": int(len(y)),
            "hr_rest": hr_rest, "hr_max": hr_max,
            "alt_base": float(np.median(alts)) if alts else None}


def recent(conn, cfg: dict, day: str) -> dict:
    """最近若干场的残差摘要（模型只用 `day` 之前的数据）。

    返回：
      available   是否可用（样本够）
      n_train     拟合样本数
      n_sessions  参与打分的场次数（含当天）
      mean_resid  `window` 场的平均残差（正 = 比预期累）
      last_resid  最后一场的残差
    """
    if not _opt(cfg, "rpe_residual_enabled"):
        return {"available": False, "reason": "disabled"}
    model = fit(conn, cfg, before_day=day)
    if model is None:
        n = len(_sessions(conn, before_day=day, day=day))
        return {"available": False,
                "reason": f"已标注活动 {n} 场 < {int(_opt(cfg, 'rpe_residual_n_min'))}",
                "n_train": n}

    # 打分只用**严格早于 day** 的场次：
    # 训练预测是「早上」给的，用当天的课去判断当天等于偷看未来。
    # 这也让打分集与拟合集同源（都是 < day），不存在训练集自我验证。
    all_s = _sessions(conn, before_day=None, day=day)
    past = [s for s in all_s if s["d"] < day]
    if not past:
        return {"available": False, "reason": "day 之前没有已标注活动"}

    # 窗口 = **最近 window 场课**（不管是不是端点），再看其中几场可用。
    # 这样「最近 3 场里有 2 场是端点答案」才是准确的标签质量描述；
    # 如果先过滤端点再取窗口，就永远看不到"全是端点"的情况。
    window = int(_opt(cfg, "rpe_residual_window"))
    recent = past[-window:]
    usable = _usable(recent, cfg)
    n_endpoint = len(recent) - len(usable)
    if not usable:
        return {"available": False,
                "reason": f"最近 {len(recent)} 场都是 RPE=1/10（端点答案），残差不可算",
                "n_endpoint_recent": n_endpoint}

    hr_rest, hr_max = model["hr_rest"], model["hr_max"]
    f = _features(all_s, hr_rest, hr_max)
    X = np.column_stack([f[k] for k in FEATURES] + [np.ones(len(all_s))])
    pred = X @ model["beta"]
    resid = np.array([s["rpe"] for s in all_s], float) - pred
    idx = {s["id"]: i for i, s in enumerate(all_s)}
    picked = [idx[s["id"]] for s in usable if s["id"] in idx]
    if not picked:
        return {"available": False, "reason": "无法定位场次"}
    vals = resid[picked]
    return {
        "available": True,
        "n_train": model["n"],
        "n_sessions": len(picked),
        "mean_resid": round(float(np.mean(vals)), 2),
        "last_resid": round(float(vals[-1]), 2),
        "sd": round(model["sd"], 2),
        "dates": [all_s[i]["d"] for i in picked],
        # 端点答案的数量：这是**标签质量**信号，不是强度信号。
        # 最近几场里如果一半是 RPE=1/10，残差就不可信，应提示用户而不是报警。
        "n_endpoint_recent": int(n_endpoint),
        # 海拔漂移：模型是用某个高度的数据拟合的，%HRR→RPE 的映射会随 PIO2 平移
        # （实测外出期 −0.9 RPE / −9% PIO2，但 n=6，只能当方向）。跨地点时残差不可比，
        # 所以这里显式标记，由调用方降级为「观察」。
        "alt_shift": _alt_shift(all_s, picked, model.get("alt_base")),
    }


ALT_SHIFT_M = 300.0     # 超过这个高差就认为「换了海拔」，残差不可跨地点比较


def _alt_shift(all_s: list[dict], picked: list[int], base: float | None) -> float | None:
    """最近几场与训练期基线的海拔差（米，取中位）。不足则返回 None。"""
    if base is None:
        return None
    alts = [all_s[i]["alt_mean_m"] for i in picked if all_s[i].get("alt_mean_m") is not None]
    if not alts:
        return None
    return round(float(np.median(alts)) - base, 1)


def explain(conn, cfg: dict, day: str) -> dict:
    """给训练预测用的一句话摘要（含是否越过阈值）。"""
    r = recent(conn, cfg, day)
    hi = float(_opt(cfg, "rpe_residual_high"))
    lo = float(_opt(cfg, "rpe_residual_low"))
    r["threshold_high"] = hi
    r["threshold_low"] = lo
    r["mode"] = str(_opt(cfg, "rpe_residual_mode")).lower()
    if not r.get("available"):
        r["level"] = "unknown"
        return r
    # 端点答案占比过高 → 残差不可信，报「标签质量」而不是「状态」
    n_used = int(r.get("n_sessions") or 0)
    n_end = int(r.get("n_endpoint_recent") or 0)
    shift = r.get("alt_shift")
    r["quality"] = ("low" if (n_used > 0 and n_end >= n_used)
                    else "alt_shift" if (shift is not None and abs(shift) > ALT_SHIFT_M)
                    else "ok")
    m = r["mean_resid"]
    if m >= hi:
        r["level"] = "high"
        r["text"] = (f"最近 {r['n_sessions']} 次训练的主观强度比负荷预测高 "
                     f"{m:+.1f} 分（阈值 +{hi:.1f}）")
    elif m <= lo:
        r["level"] = "low"
        r["text"] = (f"最近 {r['n_sessions']} 次训练的主观强度比负荷预测低 "
                     f"{m:+.1f} 分（阈值 {lo:.1f}）")
    else:
        r["level"] = "normal"
        r["text"] = f"主观强度与负荷一致（残差 {m:+.1f} 分）"
    return r


def _selftest() -> None:
    import sqlite3
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE athlete_profile (hr_rest INTEGER, hr_max INTEGER);
        INSERT INTO athlete_profile VALUES (50, 194);
        CREATE TABLE activities (id INTEGER PRIMARY KEY, start_time TEXT, sport_id TEXT,
                                 distance_km REAL, duration_min REAL, avg_hr INTEGER,
                                 alt_mean_m REAL);
        CREATE TABLE activity_labels (start_time TEXT, rpe INTEGER, feel INTEGER);
    """)
    cfg = {"training_forecast": dict(DEFAULTS)}   # n_min = 40
    # 50 场「正常」+ 3 场「异常累」
    for i in range(53):
        d = f"2026-01-{i+1:02d}" if i < 31 else f"2026-02-{i-30:02d}"
        conn.execute("INSERT INTO activities VALUES (?,?,?,?,?,?,?)",
                     (i + 1, d + " 10:00:00", "run", 10.0, 45.0, 150, 835.0))
        rpe = 3 if i < 50 else 8            # 最后 3 场异常高
        conn.execute("INSERT INTO activity_labels VALUES (?,?,?)",
                     (d + " 10:00:00", rpe, 2))
    r = recent(conn, cfg, "2026-02-25")
    assert r["available"], r
    assert r["mean_resid"] > 2.0, r        # 应检出异常偏高
    # 时间边界：01-15 之前只有 14 场 < 40 → 必须明确说"不可用"而不是硬拟合
    early = recent(conn, cfg, "2026-01-15")
    assert not early["available"], early
    assert "40" in early["reason"], early
    # 端点排除：把最后 3 场的 RPE 改成 10，应被判为"端点答案"而不是"异常偏高"
    for i in range(50, 53):
        d = f"2026-02-{i-30:02d} 10:00:00"
        conn.execute("UPDATE activity_labels SET rpe=10 WHERE start_time=?", (d,))
    r2 = recent(conn, cfg, "2026-02-25")
    assert r2.get("n_endpoint_recent", 0) >= 3, r2
    assert r2.get("level") != "high", r2
    # 海拔漂移：先把端点答案复原，再把最近 3 场挪到 81 m
    conn.execute("UPDATE activity_labels SET rpe=3")
    conn.execute("UPDATE activities SET alt_mean_m=81.0 WHERE id>50")
    r3 = explain(conn, cfg, "2026-02-25")
    assert r3.get("quality") == "alt_shift", r3
    assert abs(r3.get("alt_shift") or 0) > 300, r3
    print("rpe_residual selftest OK")
    print("  正常数据:", {k: r[k] for k in ("n_train", "n_sessions", "mean_resid")})
    print("  端点答案:", {k: r2.get(k) for k in ("mean_resid", "n_endpoint_recent", "level")})


if __name__ == "__main__":
    _selftest()
