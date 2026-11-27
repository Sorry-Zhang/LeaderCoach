from __future__ import annotations

import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import hr_zones

CFG = {"hr_zones": {"model": "lthr",
                    "lthr_lower": [0.65, 0.85, 0.90, 0.95, 1.00],
                    "hrmax_lower": [0.50, 0.60, 0.70, 0.80, 0.90],
                    "lthr_from_hrmax": 0.89, "estimate_top_n": 3},
       "source": {"active": "garmin"}}


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE athlete_profile(id INTEGER PRIMARY KEY CHECK(id=1), sex TEXT NOT NULL,"
        " hr_max INTEGER, hr_max_source TEXT, hr_rest INTEGER, hr_rest_source TEXT,"
        " sleep_need_h REAL, hr_zones TEXT NOT NULL, hr_zones_source TEXT,"
        " contraception TEXT, calendar_grid TEXT, goal_text TEXT, race_date TEXT,"
        " updated_at TEXT)")
    conn.execute(
        "CREATE TABLE activities(id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT,"
        " sport_id TEXT, start_time TEXT, distance_km REAL, intensity_domain TEXT,"
        " updated_at TEXT)")
    conn.execute(
        "CREATE TABLE activity_split_detail(id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " activity_id INTEGER, split_type TEXT, seq INTEGER, avg_hr INTEGER, duration_s REAL)")
    hr_zones.ensure_columns(conn)
    conn.execute("INSERT INTO athlete_profile(id, sex, hr_max, hr_max_source, hr_zones,"
                 " updated_at) VALUES(1,'male',194,'field_test','{}','now')")
    conn.commit()
    return conn


def _add_run(conn, start: str, hrs: list[int], secs: float = 300.0,
             aid_hrs: tuple | None = None) -> int:
    cur = conn.execute("INSERT INTO activities(source, sport_id, start_time, distance_km)"
                       " VALUES('garmin','run',?,?)", (start, len(hrs) * secs / 300.0))
    aid = cur.lastrowid
    for i, hr in enumerate(hrs):
        conn.execute("INSERT INTO activity_split_detail(activity_id, split_type, seq,"
                     " avg_hr, duration_s) VALUES(?,'km',?,?,?)", (aid, i + 1, hr, secs))
    conn.commit()
    return aid


def test_ensure_columns_idempotent():
    conn = _conn()
    hr_zones.ensure_columns(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(athlete_profile)")}
    assert {"lthr", "lthr_source", "hr_zones_model"} <= cols
    act_cols = {r[1] for r in conn.execute("PRAGMA table_info(activities)")}
    assert {"hr_zone_share", "hr_zone_model"} <= act_cols


def test_estimate_lthr_from_20min_windows():
    conn = _conn()
    # 4 场：20 min 窗口分别 182/181/180/150 → top3 均值 181，减 1 → 180
    for i, hr in enumerate((182, 181, 180, 150)):
        _add_run(conn, f"2026-10-{10 + i:02d}", [hr] * 6)
    est = hr_zones.estimate_lthr(conn, hr_max=194, cfg=CFG)
    assert est["lthr"] == 180, est
    assert est["source"].startswith("estimated:best20min")
    assert len(est["windows"]) == 3


def test_estimate_falls_back_to_hrmax_ratio():
    conn = _conn()
    est = hr_zones.estimate_lthr(conn, hr_max=190, cfg=CFG)
    assert est["lthr"] == round(190 * 0.89) == 169
    assert "no_splits" in est["source"]


def test_lthr_bounds_friel():
    conn = _conn()
    conn.execute("UPDATE athlete_profile SET lthr=181, lthr_source='field_test',"
                 " hr_zones_model='lthr' WHERE id=1")
    conn.commit()
    b = hr_zones.bounds(conn, CFG)
    # 0.65/0.85/0.90/0.95/1.00 × 181
    assert b["edges"] == {"b1_low": 118, "b2_low": 154, "b3_low": 163,
                          "b4_low": 172, "b5_low": 181}, b["edges"]
    assert b["provisional"] is False
    assert b["model"] == "lthr"


def test_bounds_provisional_when_lthr_missing():
    conn = _conn()
    _add_run(conn, "2026-10-10", [185] * 6)
    b = hr_zones.bounds(conn, CFG)
    assert b["provisional"] is True
    assert b["anchor"] > 0


def test_hrmax_model_switch():
    conn = _conn()
    conn.execute("UPDATE athlete_profile SET hr_zones_model='hrmax' WHERE id=1")
    conn.commit()
    b = hr_zones.bounds(conn, CFG)
    assert b["edges"]["b2_low"] == round(194 * 0.60)
    assert b["edges"]["b5_low"] == round(194 * 0.90)


def test_zone_share_and_domain():
    conn = _conn()
    conn.execute("UPDATE athlete_profile SET lthr=180, lthr_source='field_test',"
                 " hr_zones_model='lthr' WHERE id=1")
    conn.commit()
    b = hr_zones.bounds(conn, CFG)
    # 10 段：2 段 180（Z5）+ 8 段 120（Z1）→ high 占比 20%
    aid = _add_run(conn, "2026-10-10", [180, 180] + [120] * 8)
    share = hr_zones.zone_share_from_splits(conn, aid, b["edges"])
    assert share["b5"] == 0.2 and share["b1"] == 0.8
    assert hr_zones.recompute_activity(conn, aid, b["edges"], "lthr") == "high"
    row = conn.execute("SELECT hr_zone_share, hr_zone_model FROM activities WHERE id=?",
                       (aid,)).fetchone()
    assert json.loads(row["hr_zone_share"])["b5"] == 0.2
    assert row["hr_zone_model"] == "lthr"


def test_activity_without_splits_is_skipped():
    conn = _conn()
    conn.execute("UPDATE athlete_profile SET lthr=180, lthr_source='x',"
                 " hr_zones_model='lthr' WHERE id=1")
    cur = conn.execute("INSERT INTO activities(source, sport_id, start_time, distance_km)"
                       " VALUES('garmin','run','2026-10-01',10)")
    conn.commit()
    b = hr_zones.bounds(conn, CFG)
    assert hr_zones.recompute_activity(conn, cur.lastrowid, b["edges"], "lthr") is None


def test_apply_writes_profile_and_backfills():
    conn = _conn()
    aid = _add_run(conn, "2026-10-10", [185, 185, 185, 185, 185, 185])
    res = hr_zones.apply(conn, CFG, lthr=180, model="lthr", source="field_test:30min_tt")
    assert res["edges"]["b5_low"] == 180
    assert res["recomputed"]["total"] == 1
    prof = hr_zones.profile(conn)
    assert prof["lthr"] == 180
    assert prof["hr_zones_model"] == "lthr"
    assert json.loads(prof["hr_zones"])["b4_low"] == 171
    dom = conn.execute("SELECT intensity_domain FROM activities WHERE id=?", (aid,)).fetchone()
    assert dom["intensity_domain"] == "high"


def test_no_anchor_at_all_uses_labelled_fallback():
    conn = _conn()
    conn.execute("UPDATE athlete_profile SET hr_max=NULL WHERE id=1")
    conn.commit()
    est = hr_zones.estimate_lthr(conn, hr_max=None, cfg=CFG)
    assert est["lthr"] == round(190 * 0.89)
    assert "assumed_hr_max190" in est["source"]
    res = hr_zones.apply(conn, CFG, model="lthr")
    assert res["provisional"] is True
