from __future__ import annotations

import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import calibration, paces


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE athlete_profile(id INTEGER PRIMARY KEY CHECK(id=1), hr_max INTEGER,"
        " hr_rest INTEGER, hr_zones TEXT NOT NULL, lthr INTEGER, lthr_source TEXT,"
        " hr_zones_model TEXT, updated_at TEXT)")
    conn.execute("INSERT INTO athlete_profile(id, hr_max, hr_rest, hr_zones, updated_at)"
                 " VALUES(1,194,51,'{}','now')")
    conn.execute(
        "CREATE TABLE activities(id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT,"
        " sport_id TEXT, start_time TEXT, distance_km REAL, duration_min REAL,"
        " avg_hr INTEGER, max_hr INTEGER, rpe INTEGER)")
    conn.execute(
        "CREATE TABLE activity_split_detail(id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " activity_id INTEGER, split_type TEXT, seq INTEGER, avg_hr INTEGER, duration_s REAL)")
    conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.commit()
    return conn


def _add_runs(conn, n: int, start: str = "2026-09-01") -> None:
    from datetime import date, timedelta
    d0 = date.fromisoformat(start)
    for i in range(n):
        cur = conn.execute(
            "INSERT INTO activities(source, sport_id, start_time, distance_km, duration_min,"
            " avg_hr, max_hr) VALUES('garmin','run',?,10,50,150,175)",
            ((d0 + timedelta(days=3 * i)).isoformat(),))
        for k in range(1, 11):
            conn.execute("INSERT INTO activity_split_detail(activity_id, split_type, seq,"
                         " avg_hr, duration_s) VALUES(?,'km',?,?,300)", (cur.lastrowid, k, 150))
    conn.commit()


def test_t0_when_no_data():
    conn = _conn()
    a = calibration.assess(conn)
    assert a["hr"]["tier"] == 0 and a["pace"]["tier"] == 0
    assert "T0" in calibration.render(conn)


def test_t1_after_enough_history():
    conn = _conn()
    _add_runs(conn, 12)
    conn.execute("UPDATE athlete_profile SET lthr=181,"
                 " lthr_source='estimated:best20min(top3: x)', hr_zones_model='lthr' WHERE id=1")
    conn.execute("INSERT INTO meta(key,value) VALUES('pace_anchor', ?)",
                 ('{"vdot_point": 55.0, "vdot": 53.0, "vdot_range": [51, 58.6],'
                  ' "is_maximal": false}',))
    conn.commit()
    a = calibration.assess(conn)
    assert a["hr"]["tier"] == 1
    assert a["pace"]["tier"] == 1
    assert a["hr"]["sample"]["n_runs"] == 12


def test_hr_never_auto_upgrades_to_t2():
    conn = _conn()
    _add_runs(conn, 40)
    conn.execute("UPDATE athlete_profile SET lthr=181,"
                 " lthr_source='estimated:best20min(top3: x)', hr_zones_model='lthr' WHERE id=1")
    conn.commit()
    assert calibration.hr_tier(conn)["tier"] == 1


def test_measured_hr_reaches_t2():
    conn = _conn()
    _add_runs(conn, 12)
    conn.execute("UPDATE athlete_profile SET lthr=183,"
                 " lthr_source='field_test:30min_tt', hr_zones_model='lthr' WHERE id=1")
    conn.commit()
    assert calibration.hr_tier(conn)["tier"] == 2


def test_best_performance_requires_hr_evidence():
    conn = _conn()
    _add_runs(conn, 3)
    # 快但心率平平（不像全力）→ 不作为成绩证据
    conn.execute("INSERT INTO activities(source, sport_id, start_time, distance_km,"
                 " duration_min, avg_hr, max_hr) VALUES('garmin','run','2026-10-01',5,17.5,165,175)")
    conn.commit()
    assert paces.best_performance(conn) is None
    # 心率打满 → 成为下界证据
    conn.execute("UPDATE activities SET avg_hr=188, max_hr=192 WHERE start_time='2026-10-01'")
    conn.commit()
    p = paces.best_performance(conn)
    assert p and p["distance_m"] == 5000
    assert p["vdot"] > 55


def _fake_estimate(point=53.3, lo=51.0, hi=55.0):
    return {"available": True, "vdot_point": point, "vdot_lo": lo, "vdot_hi": hi, "n": 200}


def _fake_perf(vdot=58.6):
    return {"activity_id": 1, "date": "2026-08-21", "distance_m": 5024.0, "time_s": 1049.0,
            "vdot": vdot, "avg_hr": 169, "max_hr": 192, "rpe": None, "equivalents": {}}


def test_reanchor_conflict_uses_estimate_upper(monkeypatch):
    conn = _conn()
    monkeypatch.setattr(paces, "estimate_from_history", lambda c: _fake_estimate())
    monkeypatch.setattr(paces, "best_performance", lambda c, **kw: _fake_perf())
    r = paces.reanchor(conn, save=False)
    assert r["conflict"] is True
    assert r["vdot_point"] == 55.0           # 稳态上沿，而不是单场 58.6
    assert r["vdot_lo"] == 51.0 and r["vdot_hi"] == 58.6


def test_reanchor_without_conflict_takes_floor(monkeypatch):
    conn = _conn()
    monkeypatch.setattr(paces, "estimate_from_history", lambda c: _fake_estimate())
    monkeypatch.setattr(paces, "best_performance", lambda c, **kw: _fake_perf(56.0))
    r = paces.reanchor(conn, save=False)
    assert r["conflict"] is False
    assert r["vdot_point"] == 56.0


def test_reanchor_saves_anchor(monkeypatch):
    conn = _conn()
    monkeypatch.setattr(paces, "estimate_from_history", lambda c: _fake_estimate())
    monkeypatch.setattr(paces, "best_performance", lambda c, **kw: _fake_perf())
    r = paces.reanchor(conn, save=True)
    info = paces.load_anchor(conn)
    assert info["vdot_point"] == 55.0
    assert info["is_maximal"] is False
    assert info["evidence_conflict"] is True
    assert r["tier"] == 1
