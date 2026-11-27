"""core/altitude.py 的锚点测试。

锚点用真实 FIT 的数量级（太原 ~830 m、石家庄 ~80 m），
目的是一旦滤波/统计逻辑被改动就立刻报警。
"""
from __future__ import annotations

import sqlite3

import pytest

from core import altitude as alt
from core.environment import pio2_rel, vo2max_penalty_pct


def _ramp(n=200, base=830.0, slope=0.005):
    return [(i * 4.0, base + slope * i) for i in range(n)]


def test_basic_stats():
    s = alt.altitude_stats(_ramp())
    assert s["status"] == "ok"
    assert s["samples"] == 200
    assert 830.0 <= s["mean_m"] <= 831.5
    assert s["source"] is None


def test_source_is_recorded():
    s = alt.altitude_stats(_ramp(), source="enhanced_altitude")
    assert s["source"] == "enhanced_altitude"


def test_empty_and_all_none():
    assert alt.altitude_stats([])["status"] == "missing"
    assert alt.altitude_stats([(0, None), (4, None)])["status"] == "missing"
    s = alt.altitude_stats([])
    assert s["mean_m"] is None and s["samples"] == 0


def test_partial_below_min_samples():
    s = alt.altitude_stats([(i * 4.0, 700.0) for i in range(alt.MIN_SAMPLES - 1)])
    assert s["status"] == "partial"
    s = alt.altitude_stats([(i * 4.0, 700.0) for i in range(alt.MIN_SAMPLES)])
    assert s["status"] == "ok"


def test_median_filter_kills_single_spike():
    """单个气压计跳变（+100 m）不应污染 max/sd。"""
    pts = [(i * 4.0, 830.0) for i in range(100)]
    pts[50] = (200.0, 930.0)
    s = alt.altitude_stats(pts)
    assert s["max_m"] < 860, s
    assert s["sd_m"] < 10, s


def test_median_filter_keeps_real_climb():
    """真实爬坡（持续 100 m）必须保留，不能被滤波抹掉。"""
    pts = [(i * 4.0, 800.0 + i) for i in range(100)]   # 100 点爬升 99 m
    s = alt.altitude_stats(pts)
    assert s["max_m"] - s["min_m"] > 80, s


def test_sd_matches_flat_vs_hilly():
    flat = alt.altitude_stats([(i * 4.0, 830.0) for i in range(100)])
    hilly = alt.altitude_stats([(i * 4.0, 830.0 + (i % 20) * 2.0) for i in range(100)])
    assert flat["sd_m"] < 1.0
    assert hilly["sd_m"] > 5.0


def test_start_end_for_point_to_point():
    pts = [(0, 800.0), (1000, 810.0), (2000, 820.0)]
    s = alt.altitude_stats(pts)
    # 起终点取未滤波首末值：点对点路线要的是真实位置
    assert s["start_m"] == pytest.approx(800.0, abs=0.1)
    assert s["end_m"] == pytest.approx(820.0, abs=0.1)


def test_site_label():
    assert alt.site_label(835, 835) == "home"
    assert alt.site_label(870, 835) == "home"          # tol 60 m 内算主场
    assert alt.site_label(81, 835) == "away_low"
    assert alt.site_label(2400, 835) == "away_high"
    assert alt.site_label(None) == "unknown"
    assert alt.site_label(835) == "835m"


def test_derived_uses_single_source_of_truth():
    d = alt.derived(2400)
    assert d["vo2_penalty_pct"] == pytest.approx(vo2max_penalty_pct(2400), abs=1e-9)
    assert d["pio2_rel_vs_ref"] == pytest.approx(pio2_rel(2400), abs=1e-4)   # 存 4 位小数
    assert alt.derived(None) == {}


def test_ensure_columns_is_idempotent():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE activities (id INTEGER PRIMARY KEY, sport_id TEXT)")
    alt.ensure_columns(conn)
    n1 = len(list(conn.execute("PRAGMA table_info(activities)")))
    alt.ensure_columns(conn)
    n2 = len(list(conn.execute("PRAGMA table_info(activities)")))
    assert n1 == n2 == 2 + len(alt.ACTIVITY_ALT_COLUMNS)   # id + sport_id + 9


def test_ensure_columns_no_table():
    conn = sqlite3.connect(":memory:")
    alt.ensure_columns(conn)      # 不应抛异常


def test_write_and_read_roundtrip():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE activities (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO activities(id) VALUES (1)")
    alt.ensure_columns(conn)
    s = alt.altitude_stats(_ramp(), source="enhanced_altitude")
    alt.write_activity(conn, 1, s)
    got = alt.read_activity(conn, 1)
    assert got["alt_status"] == "ok"
    assert got["alt_source"] == "enhanced_altitude"
    assert got["alt_samples"] == 200
    assert got["alt_mean_m"] == s["mean_m"]


def test_write_indoor_overrides_status():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE activities (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO activities(id) VALUES (1)")
    alt.ensure_columns(conn)
    alt.write_activity(conn, 1, alt.altitude_stats(_ramp()), indoor=1)
    assert alt.read_activity(conn, 1)["alt_status"] == "indoor"


def test_read_activity_tolerates_missing_columns():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE activities (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO activities(id) VALUES (1)")
    assert alt.read_activity(conn, 1) == {}
