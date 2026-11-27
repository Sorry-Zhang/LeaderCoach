"""逐场绝对海拔：从 FIT 的 `enhanced_altitude` 还原，挂到 activities。

为什么需要（docs/altitude_weather_effects.md §4）
------------------------------------------------
此前海拔是用「日期窗口」代理的（2026-08-13~08-29 算石家庄、其余算太原）。
这个代理有两个致命缺陷：
  1. 只要换一个没记录的出差地点，代理就静默失效，且**不会报错**；
  2. 无法区分「一周内往返两地」，也无法处理路线本身的爬升分布。

`enhanced_altitude` 是气压高度（分辨率 0.1 m、采样约 4 m），本身比 GPS 高度可靠，
且已经在 `core/grade.py` 里用于坡度与 GAP 计算——这里只是把**绝对值**也留下来。

设计约定
--------
- **schema v1.7 的 DDL 冻结在 db/schema.sql，只许追加**：本模块用 `ALTER TABLE ADD COLUMN`
  幂等追加（与 `core/grade.py::ensure_columns`、`core/store_ext.py::_migrate_split_columns` 同一模式）。
- **只存原始统计量，不存派生量**。PIO2、VO2max 惩罚、HRmax 修正都由
  `core/environment.py` 在运行时从 `alt_mean_m` 算出——避免同一事实存两份、
  改公式时忘记回填。
- 采样点少于 `MIN_SAMPLES` 时标记 `partial`，避免用 3 个点算出「平均海拔」。
- 室内（跑步机）标记 `indoor`，不参与任何海拔分析。

用法
----
    # 幂等建列（core.db.get_conn 之外单独调用亦可）
    from core import altitude
    altitude.ensure_columns(conn)

    # 从 FIT 的逐点序列算统计量（fit_parser 里已算好，直接复用）
    stats = altitude.altitude_stats([(d, alt), ...])

    # 回填整个库
    python -m scripts.backfill_altitude
"""

from __future__ import annotations

import math

# 少于这么多有效海拔点就不信这个平均值（FIT 采样约 4 m/点 → 20 点 ≈ 80 m）
MIN_SAMPLES = 20

# 室内项目没有有意义的绝对海拔
INDOOR_SPORTS = ("treadmill_running", "indoor_running", "indoor_cycling",
                 "indoor_rowing", "strength_training", "indoor_cardio")

ACTIVITY_ALT_COLUMNS = (
    ("alt_mean_m", "REAL"),      # 采样平均绝对海拔（m）
    ("alt_min_m", "REAL"),
    ("alt_max_m", "REAL"),
    ("alt_sd_m", "REAL"),        # 场内海拔标准差：区分「平路」与「起伏路线」
    ("alt_start_m", "REAL"),     # 起点海拔（点到点路线用）
    ("alt_end_m", "REAL"),
    ("alt_samples", "INTEGER"),  # 有效采样点数（数据质量）
    ("alt_source", "TEXT"),      # enhanced_altitude | altitude
    ("alt_status", "TEXT"),      # ok | partial | indoor | missing
)


def ensure_columns(conn) -> None:
    """幂等追加海拔列到 activities。"""
    try:
        have = {r[1] for r in conn.execute("PRAGMA table_info(activities)")}
    except Exception:  # noqa: BLE001
        return
    if not have:
        return
    for name, ddl in ACTIVITY_ALT_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE activities ADD COLUMN {name} {ddl}")
    try:
        conn.execute("CREATE INDEX IF NOT EXISTS idx_act_alt ON activities(alt_mean_m)")
    except Exception:  # noqa: BLE001
        pass


def _median_filter(vals: list[float], k: int = 5) -> list[float]:
    """中位数滤波，抑制气压计瞬时跳变（与 core.grade 同口径）。"""
    if len(vals) < 3:
        return list(vals)
    half = max(1, k // 2)
    out = []
    for i in range(len(vals)):
        lo, hi = max(0, i - half), min(len(vals), i + half + 1)
        window = sorted(vals[lo:hi])
        n = len(window)
        out.append(window[n // 2] if n % 2 else 0.5 * (window[n // 2 - 1] + window[n // 2]))
    return out


def altitude_stats(pts, source: str | None = None,
                   min_samples: int = MIN_SAMPLES) -> dict:
    """由 [(累计距离m, 海拔m)] 序列算绝对海拔统计量。

    只取海拔非 None 的点。做一次中位数滤波以压掉气压计单点跳变
    （实测单点跳变可达 5–10 m，会污染 sd 与 max）。

    >>> s = altitude_stats([(i * 4.0, 800 + 0.01 * i) for i in range(100)])
    >>> s["status"], round(s["mean_m"], 1)
    ('ok', 800.5)
    """
    vals = [a for _, a in pts if a is not None]
    n = len(vals)
    if n == 0:
        return {"mean_m": None, "min_m": None, "max_m": None, "sd_m": None,
                "start_m": None, "end_m": None, "samples": 0,
                "source": source, "status": "missing"}
    raw = [float(v) for v in vals]
    clean = _median_filter(raw, 5)
    mean = sum(clean) / n
    var = sum((v - mean) ** 2 for v in clean) / n
    return {
        "mean_m": round(mean, 1),
        "min_m": round(min(clean), 1),
        "max_m": round(max(clean), 1),
        "sd_m": round(math.sqrt(var), 1),
        # 起终点用**未滤波**的首末值：中位数滤波在序列两端窗口不对称，
        # 会把起点往后续数值拉（真实爬坡时偏差可达数米）。
        # start/end 的用途是「这场从哪跑到哪」，要的是实际位置，不是平滑值。
        "start_m": round(raw[0], 1),
        "end_m": round(raw[-1], 1),
        "samples": n,
        "source": source,
        "status": "ok" if n >= min_samples else "partial",
    }


def write_activity(conn, activity_id: int, stats: dict, indoor: int | None = None) -> None:
    """把统计量写进 activities（幂等）。"""
    status = stats.get("status") or "missing"
    if indoor:
        status = "indoor"
    conn.execute(
        "UPDATE activities SET alt_mean_m=?, alt_min_m=?, alt_max_m=?, alt_sd_m=?, "
        "alt_start_m=?, alt_end_m=?, alt_samples=?, alt_source=?, alt_status=? "
        "WHERE id=?",
        (stats.get("mean_m"), stats.get("min_m"), stats.get("max_m"), stats.get("sd_m"),
         stats.get("start_m"), stats.get("end_m"), stats.get("samples"),
         stats.get("source"), status, activity_id))


def read_activity(conn, activity_id: int) -> dict:
    """读取已写入的海拔列。列还不存在（未 ensure_columns）时返回空 dict。"""
    try:
        row = conn.execute(
            "SELECT alt_mean_m, alt_min_m, alt_max_m, alt_sd_m, alt_start_m, alt_end_m, "
            "alt_samples, alt_source, alt_status FROM activities WHERE id=?",
            (activity_id,)).fetchone()
    except Exception:  # noqa: BLE001
        return {}
    return dict(row) if row else {}


def site_label(alt_mean_m: float | None, base_alt_m: float | None = None,
               tol_m: float = 60.0) -> str:
    """把逐场海拔归成「主场 / 外出（高）」等标签，替代日期窗口代理。

    `base_alt_m` 通常取近 90 天海拔中位数（= 常训海拔）。
    """
    if alt_mean_m is None:
        return "unknown"
    if base_alt_m is None:
        return f"{alt_mean_m:.0f}m"
    d = alt_mean_m - base_alt_m
    if abs(d) <= tol_m:
        return "home"
    return "away_high" if d > 0 else "away_low"


def derived(alt_mean_m: float | None, ref_alt_m: float = 0.0) -> dict:
    """派生量：PIO2 比例、VO2max 惩罚、该海拔下的 HRmax 修正。

    从 `core.environment` 取实现，保证只有一处公式。
    """
    if alt_mean_m is None:
        return {}
    from core import environment as env
    return {
        "pio2_rel_vs_ref": round(env.pio2_rel(alt_mean_m, ref_alt_m), 4),
        "pio2_mmhg": round(env.pio2_mmhg(alt_mean_m), 1),
        "vo2_penalty_pct": round(env.vo2max_penalty_pct(alt_mean_m), 2),
    }


def _selftest() -> None:
    s = altitude_stats([(i * 4.0, 800.0 + 0.01 * i) for i in range(100)])
    assert s["status"] == "ok" and s["samples"] == 100
    assert 800.0 <= s["mean_m"] <= 801.0, s
    assert altitude_stats([])["status"] == "missing"
    assert altitude_stats([(0, None), (4, None)])["status"] == "missing"
    # 少于 MIN_SAMPLES → partial
    assert altitude_stats([(i * 4.0, 700.0) for i in range(5)])["status"] == "partial"
    # 单点跳变应被中位数滤波压掉
    spike = [(i * 4.0, 800.0) for i in range(50)]
    spike[25] = (100.0, 900.0)
    assert altitude_stats(spike)["max_m"] < 850, altitude_stats(spike)
    # 站点标签
    assert site_label(835, 835) == "home"
    assert site_label(81, 835) == "away_low"
    assert site_label(2400, 835) == "away_high"
    assert site_label(None) == "unknown"
    d = derived(2400)
    assert d["vo2_penalty_pct"] == -13.23, d
    print("altitude selftest OK")


if __name__ == "__main__":
    _selftest()
