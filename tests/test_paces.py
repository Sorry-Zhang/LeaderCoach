"""core/paces.py 的锚点测试。

这里的判据是**内部自洽**而不是"对上 Daniels 印刷表"——因为公开实现的方程
与印刷表系统性差约 2 个 VDOT 点（见模块 docstring）。自洽性才是可验证的。
"""
from __future__ import annotations

import pytest

from core import paces as P


def test_roundtrip_race_to_vdot_to_race():
    """锚点 → VDOT → 该距离的最好表现，必须还原回原时间。"""
    for dm, sec in ((5000, 19 * 60 + 57), (10000, 41 * 60 + 30),
                    (21097, 95 * 60), (42195, 3 * 3600 + 20 * 60)):
        vd = P.vdot_from_race(dm, sec)
        v = P._solve_v_for_vdot_time(vd, sec / 60.0)
        back = dm / v * 60.0
        assert abs(back - sec) < 5.0, (dm, sec, back)


def test_vo2_equation_known_values():
    # v=200 m/min（5:00/km）→ 约 35.8 ml/kg/min（Daniels 方程的通行量级）
    assert P.vo2_at_speed(200) == pytest.approx(35.8, abs=1.0)
    # 单调增
    assert P.vo2_at_speed(300) > P.vo2_at_speed(250) > P.vo2_at_speed(200)


def test_pct_max_decreases_with_duration():
    assert P.pct_max(5) > P.pct_max(30) > P.pct_max(120) > P.pct_max(300)
    # 长时极限趋近 0.8（公式结构决定）
    assert 0.78 < P.pct_max(600) < 0.85


def test_zones_are_ordered_and_sane():
    """区间必须单调：E 最慢，R 最快；且每区快端 < 慢端。"""
    t = P.pace_table(50.0)
    slow = [r["pace_slow_min"] for r in t]
    assert all(a > b for a, b in zip(slow, slow[1:])), slow
    for r in t:
        assert r["pace_fast_min"] < r["pace_slow_min"], r
    # 量级检查：VDOT 50 的 E 配速应在 4:30–6:30/km 之间（不是 3:xx 也不是 8:xx）
    e = next(r for r in t if r["zone"] == "E")
    assert 4.5 < e["pace_slow_min"] < 6.5, e
    # I 配速应快于 T 但不应快到离谱（早期 bug 曾给出 3:35，那比 5K 配速还快 30s）
    i = next(r for r in t if r["zone"] == "I")
    assert 3.6 < i["pace_fast_min"] < 4.4, i


def test_higher_vdot_is_faster_everywhere():
    a = {r["zone"]: r for r in P.pace_table(40.0)}
    b = {r["zone"]: r for r in P.pace_table(55.0)}
    for z in a:
        assert b[z]["pace_slow_min"] < a[z]["pace_slow_min"], z
        assert b[z]["pace_fast_min"] < a[z]["pace_fast_min"], z


def test_i_pace_close_to_5k_pace():
    """I 配速应接近该能力下的 5K 配速（Daniels 的定义），误差 < 20 s/km。"""
    vd = 50.0
    i_zone = next(r for r in P.pace_table(vd) if r["zone"] == "I")
    v5k = P._solve_v_for_vdot_time(vd, 20.0)          # 5K ≈ 20 min
    p5k = P.pace_from_speed(v5k)
    assert abs(i_zone["pace_fast_min"] - p5k) < 0.35, (i_zone, p5k)


def test_parse_anchor_forms():
    assert P.parse_anchor("10k=41:30") == (10000.0, 2490.0)
    assert P.parse_anchor("5k=19:45") == (5000.0, 1185.0)
    assert P.parse_anchor("10000=41:30") == (10000.0, 2490.0)
    assert P.parse_anchor("half=1:31:54") == (21097, 5514)
    assert P.parse_anchor("10k=2490") == (10000.0, 2490.0)
    with pytest.raises(ValueError):
        P.parse_anchor("10k")
    with pytest.raises(ValueError):
        P.parse_anchor("nonsense=41:30")


def test_analyse_returns_equivalents_including_anchor_distance():
    r = P.analyse(10000, 41 * 60 + 30)
    assert r["available"] is True
    assert r["equivalents"]["10k"] == "41:30"       # 必须还原锚点
    assert len(r["paces"]) == 5
    assert set(r["prescriptions"]) == {"E_轻松", "T_阈值", "I_间歇", "R_重复"}


def test_fmt_helpers():
    assert P.fmt_pace(4.5) == "4:30"
    assert P._fmt_time(2490) == "41:30"
    assert P._fmt_time(5514) == "1:31:54"


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        P.vdot_from_race(10000, 0)
    with pytest.raises(ValueError):
        P.vdot_from_race(0, 2490)


# ─────────────── 锚点持久化与计划渲染 ───────────────

def _conn():
    import sqlite3
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return c


def test_save_and_load_anchor():
    c = _conn()
    info = P.save_anchor(c, 4705, 17.93 * 60, source="test",
                         effort_note="非全力 → 下界")
    assert info["is_maximal"] is False
    got = P.load_anchor(c)
    assert got["vdot"] == pytest.approx(info["vdot"])
    assert got["source"] == "test"


def test_load_anchor_missing_returns_none():
    assert P.load_anchor(_conn()) is None


def test_plan_paces_none_without_anchor():
    assert P.plan_paces(_conn()) is None


def test_plan_paces_has_all_zones():
    c = _conn()
    P.save_anchor(c, 10000, 41 * 60 + 30)
    pp = P.plan_paces(c)
    assert {"E", "M", "T", "I", "R"} <= set(pp)
    assert pp["_vdot"] > 0


def test_annotate_plan_without_anchor_says_so():
    days = {"tue": {"day_type": "single", "sessions": [
        {"sport_id": "run", "slot": "primary_quality", "pace_zone": "I"}]}}
    out = P.annotate_plan(days, None)
    s = out["tue"]["sessions"][0]
    assert s["target_pace"] is None
    assert "未设锚点" in s["workout"]


def test_annotate_plan_renders_executable_text():
    c = _conn()
    P.save_anchor(c, 10000, 41 * 60 + 30)
    pp = P.plan_paces(c)
    days = {"tue": {"day_type": "single", "sessions": [
        {"sport_id": "run", "slot": "primary_quality", "pace_zone": "I"}]}}
    s = P.annotate_plan(days, pp)["tue"]["sessions"][0]
    assert "×" in s["workout"] and "/km" in s["workout"]


def test_structure_overrides_slot_zone():
    """adapt_week 会把 intervals 改成 threshold，配速区必须跟着变。"""
    s = {"sport_id": "run", "slot": "primary_quality", "pace_zone": "I",
         "structure": "threshold"}
    assert P.zone_for(s) == "T"
    s2 = {"sport_id": "run", "slot": "primary_quality", "pace_zone": "I", "structure": None}
    assert P.zone_for(s2) == "I"


def test_long_run_uses_easy_pace_not_marathon():
    """长跑必须以 E 为底：曾把 primary_long 映射成 M，110 min 长跑被写成 15–25 min @M。"""
    c = _conn()
    P.save_anchor(c, 10000, 41 * 60 + 30)
    pp = P.plan_paces(c)
    assert P.render_workout("L", pp)["pace"] == P.render_workout("E", pp)["pace"]
    s = {"sport_id": "run", "slot": "primary_long", "pace_zone": "L", "structure": None}
    assert P.zone_for(s) == "L"


# ─────────────── 每周质量课次数（H-011） ───────────────

def test_ensure_quality_upgrades_easy_run():
    from core.templates import build_week, ensure_quality_sessions
    from core.config import load_config
    cfg = load_config()
    w = build_week("T1_base", 1900.0, cfg)
    n0 = sum(1 for d in w["days"].values() for s in d["sessions"]
             if s.get("slot") in ("primary_quality", "primary_quality_2"))
    assert n0 == 1                                  # T1_base 只给 1 次
    w2 = ensure_quality_sessions(w, 2, cfg)
    n1 = sum(1 for d in w2["days"].values() for s in d["sessions"]
             if s.get("slot") in ("primary_quality", "primary_quality_2"))
    assert n1 == 2
    assert w2["quality_count"] == 2


def test_ensure_quality_noop_when_enough():
    from core.templates import build_week, ensure_quality_sessions
    from core.config import load_config
    cfg = load_config()
    w = ensure_quality_sessions(build_week("T2_progress", 1900.0, cfg), 2, cfg)
    # T2 本身就有 2 次，不应再改
    assert w.get("quality_count") is None


def test_ensure_quality_respects_required_one():
    from core.templates import build_week, ensure_quality_sessions
    from core.config import load_config
    cfg = load_config()
    w = build_week("T1_base", 1900.0, cfg)
    assert ensure_quality_sessions(w, 1, cfg) is w      # 原样返回


def test_upgraded_quality_uses_srpe_au():
    """升级后的 AU 必须用 sRPE（RPE×min），不是预算百分比。"""
    from core.templates import build_week, ensure_quality_sessions
    from core.config import load_config
    cfg = load_config()
    w = ensure_quality_sessions(build_week("T1_base", 1900.0, cfg), 2, cfg)
    q2 = [s for d in w["days"].values() for s in d["sessions"]
          if s.get("slot") == "primary_quality_2"][0]
    assert q2["planned_au"] == pytest.approx(q2["planned_rpe"] * q2["planned_min"], rel=0.05)


# ─────────── 没有全力计时时的替代估计（多场稳态反解） ───────────

def test_vdot_from_steady_closed_form():
    """vo2 = %HRR·(VDOT−3.5)+3.5 的闭式逆解，必须与正算往返一致。"""
    for vd in (45.0, 53.0, 60.0):
        for h in (0.65, 0.80, 0.90):
            vo2 = h * (vd - P.VO2_REST) + P.VO2_REST
            assert P.vdot_from_steady(vo2, h) == pytest.approx(vd, abs=1e-9)


def test_vdot_from_steady_rejects_zero_hrr():
    with pytest.raises(ValueError):
        P.vdot_from_steady(40.0, 0.0)


def test_estimate_from_history_needs_data():
    import sqlite3
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript("""
        CREATE TABLE athlete_profile (hr_rest INTEGER, hr_max INTEGER);
        INSERT INTO athlete_profile VALUES (50, 194);
        CREATE TABLE activities (start_time TEXT, sport_id TEXT, distance_km REAL,
                                 duration_min REAL, avg_hr INTEGER);
    """)
    r = P.estimate_from_history(c)
    assert r["available"] is False


def test_estimate_from_history_recovers_known_vdot():
    """造一批「已知 VDOT 55」的稳态跑，反解应回到 55 附近。"""
    import sqlite3
    import numpy as np
    vd_true, h0, h1 = 55.0, 50.0, 194.0
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript("""
        CREATE TABLE athlete_profile (hr_rest INTEGER, hr_max INTEGER);
        INSERT INTO athlete_profile VALUES (50, 194);
        CREATE TABLE activities (start_time TEXT, sport_id TEXT, distance_km REAL,
                                 duration_min REAL, avg_hr INTEGER);
    """)
    rng = np.random.default_rng(5)
    for i in range(60):
        h = float(rng.uniform(0.62, 0.86))
        vo2 = h * (vd_true - P.VO2_REST) + P.VO2_REST
        # 由 vo2 反解速度（m/min）→ 得到配速与时长
        v = P._solve_speed(vo2)
        dur = float(rng.uniform(25, 70))
        dist_km = v * dur / 1000.0
        hr = int(round(h0 + h * (h1 - h0)))
        c.execute("INSERT INTO activities VALUES (?,?,?,?,?)",
                  (f"2026-{(i % 6) + 1:02d}-{(i % 27) + 1:02d} 10:00:00", "run",
                   round(dist_km, 3), round(dur, 2), hr))
    r = P.estimate_from_history(c)
    assert r["available"] and r["n"] >= 50
    assert abs(r["vdot_point"] - vd_true) < 1.5, r


def test_calibration_text_present_for_quality_zones():
    c = _conn()
    P.save_anchor(c, 10000, 41 * 60 + 30)
    pp = P.plan_paces(c)
    for z in ("I", "R", "T"):
        w = P.render_workout(z, pp)
        assert w["calibration"], z
        # 每条自校准规则都要提到"第 1 组"或"首组"——说明它是逐组生效的
        assert ("首组" in w["text"]) or ("第 1 组" in w["text"]), z


def test_plan_paces_prefers_point_over_lower_bound():
    c = _conn()
    est = {"available": True, "vdot_point": 60.0, "vdot_lo": 58.0,
           "vdot_hi": 62.0, "n": 100}
    info = P.save_anchor(c, 4705, 1075.8, estimate=est)
    assert info["vdot_point"] == 60.0
    assert info["vdot"] == pytest.approx(52.5, abs=0.2)
    assert P.plan_paces(c)["_vdot"] == 60.0


# ─────────────── 计划装配顺序（easy 跑不能被挤掉） ───────────────

def test_ensure_quality_before_adapt_keeps_easy_run():
    """先补质量课再 adapt：否则 adapt 会把唯一的轻松跑换成骑行。

    回归测试：曾出现「周三 easy→other（次要项目补位）」+「周六 easy→质量课」，
    结果一周里真跑的轻松跑 = 0 次。
    """
    from core.adapt import adapt_week
    from core.config import load_config
    from core.templates import build_week, ensure_quality_sessions
    cfg = load_config()
    hist = {"run": 200, "climb": 40, "strength": 30, "other": 60}
    w = build_week("T1_base", 1900.0, cfg)
    w = ensure_quality_sessions(w, 2, cfg)
    w = adapt_week(w, hist, focus=None, week_index=0)
    easy_runs = [s for d in w["days"].values() for s in d["sessions"]
                 if s.get("slot") == "primary_easy" and s.get("sport_id") == "run"]
    assert len(easy_runs) >= 1, [s for d in w["days"].values() for s in d["sessions"]]


def test_save_anchor_is_upsert():
    """同一个 key 再写一次必须覆盖，不能插出第二行。"""
    c = _conn()
    P.save_anchor(c, 10000, 41 * 60 + 30)
    v1 = P.load_anchor(c)["vdot"]
    P.save_anchor(c, 5000, 18 * 60 + 30)     # 明显更强的成绩
    v2 = P.load_anchor(c)["vdot"]
    assert v2 > v1
    n = c.execute("SELECT COUNT(*) FROM meta WHERE key=?", (P.META_KEY,)).fetchone()[0]
    assert n == 1


def test_cli_dry_run_does_not_touch_db():
    """`--anchor X --dry-run` 只打印，不写库。"""
    import sqlite3
    from core import db as dbmod
    calls = {"n": 0}
    orig = dbmod.get_conn

    def _spy(*a, **k):
        calls["n"] += 1
        raise AssertionError("dry-run 不应打开数据库")

    dbmod.get_conn = _spy
    try:
        rc = P.main(["--anchor", "10k=41:30", "--dry-run"])
    finally:
        dbmod.get_conn = orig
    assert rc == 0 and calls["n"] == 0
