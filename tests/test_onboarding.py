"""冷启动门控：档案为空 / 无基线时不得排课，准备度不得凭空产出。

背景（docs/onboarding_design.md 硬伤 #1）：
空库 `init` 之后 `today` 仍输出 `run 110 min / RPE 4 / AU 0` 与 `Readiness 75.0`。
前者是 `templates/T1_base.json` 的常量，后者是「只有 TSB=0 一个支柱」的插值结果
（CTL=ATL=0 → TSB=0 → 75 分）。两个数字都不是用户的，属于凭空值。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import db as dbmod
from core import onboarding
from core.config import DEFAULTS
from core.engine import compute_readiness
from ml.today import today as today_report

ROOT = Path(__file__).resolve().parent.parent


def _fresh_cfg(tmp: Path) -> dict:
    """新建一个空库。_root 仍指向仓库（模板/提示词要读），只有 db 路径是临时文件。"""
    cfg = deepcopy(DEFAULTS)
    cfg["_root"] = str(ROOT)
    cfg["paths"]["db"] = str(tmp / "coach.db")
    dbmod.init_db(cfg)
    return cfg


def _add_profile(conn, **over):
    row = {"sex": "male", "hr_max": 194, "hr_rest": 51, "sleep_need_h": 7.5,
           "hr_zones": "{}", "updated_at": "2026-11-01 00:00:00"}
    row.update(over)
    cols = list(row)
    conn.execute(
        f"INSERT INTO athlete_profile(id,{','.join(cols)}) VALUES(1,{','.join('?' for _ in cols)})",
        [row[c] for c in cols])
    conn.commit()


def _declare_sports(conn, cfg):
    return onboarding.save_sport_registry(conn, cfg, sports=[
        {"sport_id": "run", "display_name": "跑步", "family": "run_family",
         "role": "primary", "load_path": "srpe+hr_cross", "pattern": "lower_impact",
         "priority": 1, "weekly_sessions_min": 3, "weekly_sessions_max": 5,
         "maintenance_floor_sessions": 3, "target_load_share": 0.75},
        {"sport_id": "strength", "display_name": "力量", "family": "strength",
         "role": "support", "load_path": "srpe", "pattern": "exercise_level",
         "priority": 2, "weekly_sessions_min": 1, "weekly_sessions_max": 3,
         "maintenance_floor_sessions": 1, "target_load_share": 0.25},
    ])


def _add_load_days(conn, n: int, source: str = "garmin", start="2026-10-01", load=400.0):
    d0 = date.fromisoformat(start)
    for i in range(n):
        day = (d0 + timedelta(days=i)).isoformat()
        conn.execute(
            "INSERT INTO activities(source, external_id, start_time, sport_id, "
            "duration_min, load_final) VALUES(?,?,?,?,?,?)",
            (source, f"ext-{day}", f"{day} 07:00:00", "run", 60.0, load))
    conn.commit()


# ── 状态机 ─────────────────────────────────────────────────

def test_empty_db_is_new_and_cannot_plan():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            st = onboarding.status(conn, cfg)
        finally:
            conn.close()
        assert st["state"] == "new"
        assert st["can_plan"] is False
        assert "profile_incomplete" in st["blocked_reasons"]
        fields = {m["field"] for m in st["missing_fields"]}
        assert {"sex", "hr_max", "hr_rest", "sleep_need_h"} <= fields
        assert st["baseline"]["load_days"] == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_empty_db_today_refuses_without_numbers():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            r = today_report(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert r["error"] == "E_ONBOARDING_REQUIRED"
        assert r["今日安排"] == []
        assert r["周预算_AU"] is None
        assert r["状态"]["Readiness"] is None
        assert r["状态"]["CTL"] is None
        assert "110" not in str(r)
        assert r["onboarding"]["can_plan"] is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_profile_without_baseline_still_blocks():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _add_profile(conn)
            _declare_sports(conn, cfg)
            _add_load_days(conn, 3)          # 3 天 < min_baseline_days=7
            st = onboarding.status(conn, cfg)
        finally:
            conn.close()
        assert st["missing_fields"] == []
        assert st["state"] == "profile_done"
        assert st["can_plan"] is False
        assert st["blocked_reasons"] == ["no_baseline"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_profile_and_baseline_allows_planning():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _add_profile(conn)
            _declare_sports(conn, cfg)
            _add_load_days(conn, 10)
            st = onboarding.status(conn, cfg)
            r = today_report(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert st["can_plan"] is True
        assert st["state"] == "data_linked"
        assert st["baseline"]["days_to_trustworthy"] == 18
        assert "error" not in r
        assert r["今日安排"], r
        assert r["onboarding"]["can_plan"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_build_plan_cannot_bypass_gate():
    """直接调 build_plan（如 `python -m ml.plan_audit`）也不能拿到模板课表。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            from ml.plan_audit import build_plan
            with pytest.raises(onboarding.OnboardingRequired):
                build_plan(conn, cfg, "2026-11-29")
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── 准备度不得凭空产出 ──────────────────────────────────────

_W = {"hrv": 0.25, "tsb": 0.25, "sleep": 0.20, "rhr": 0.15, "subjective": 0.15}


def test_single_pillar_gives_no_score():
    """CTL=ATL=0 的空库只剩 TSB 一个支柱，不能插值成 75 分。"""
    r = compute_readiness(None, 0.0, None, None, None, None, _W)
    assert r["score"] is None
    assert r["confidence"] == "low"
    assert r["insufficient"] is True


def test_tsb_excluded_when_no_baseline():
    r = compute_readiness(-6, 0.0, 7.2, 2, None, None, _W, tsb_valid=False)
    assert "tsb" not in r["pillars"]
    assert r["score"] is not None          # hrv / sleep / rhr 三个支柱仍可评分


def test_min_pillars_respected():
    r = compute_readiness(None, -126, 7.2, None, None, None, _W, min_pillars=3)
    assert r["score"] is None              # 只有 2 个支柱，配置要求 ≥3 时不给分
    r2 = compute_readiness(None, -126, 7.2, None, None, None, _W)   # 默认 ≥2
    assert r2["score"] is not None


# ── 已有开发库不受影响 ─────────────────────────────────────

def test_existing_dev_db_still_ready():
    """迁移不锁死老库：开发库档案齐全、活动 600+ 条，必须仍然 can_plan。"""
    db_file = ROOT / "db" / "coach.db"
    if not db_file.exists():
        pytest.skip("没有开发库")
    cfg = deepcopy(DEFAULTS)
    cfg["_root"] = str(ROOT)
    cfg["paths"]["db"] = "db/coach.db"
    conn = dbmod.get_conn(cfg)
    try:
        st = onboarding.status(conn, cfg)
    finally:
        conn.close()
    assert st["can_plan"] is True, st
    assert st["baseline"]["load_days"] >= 28


# ── 对话式建档案：写入通道 ─────────────────────────────────

def test_save_profile_partial_update_and_validation():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            out = onboarding.save_profile(conn, cfg, sex="male", hr_max=194)
            assert out["saved"] == ["hr_max", "hr_max_source", "sex"]
            assert out["onboarding"]["missing_fields"]       # 还缺 hr_rest / sleep
            # 再补一项，不能把上一步的 sex/hr_max 清掉
            onboarding.save_profile(conn, cfg, hr_rest=51, sleep_need_h=7.5)
            prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
            assert prof["sex"] == "male" and prof["hr_max"] == 194 and prof["hr_rest"] == 51
            # 五区随锚点刷新
            assert prof["lthr"] and prof["lthr_source"]
            with pytest.raises(ValueError):
                onboarding.save_profile(conn, cfg, sex="unspecified")
            with pytest.raises(ValueError):
                onboarding.save_profile(conn, cfg, hr_max=400)
            with pytest.raises(ValueError):
                onboarding.save_profile(conn, cfg)        # 没有任何字段
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_save_sport_registry_replaces_seed_and_keeps_history():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _add_load_days(conn, 2)          # 有 run 的历史活动 → 不能物理删除
            out = onboarding.save_sport_registry(conn, cfg, sports=[
                {"sport_id": "run", "display_name": "跑步", "family": "run_family",
                 "role": "primary", "load_path": "srpe+hr_cross",
                 "pattern": "lower_impact", "priority": 1, "target_load_share": 1.0},
            ])
            assert "run" in out["declared"]
            rows = {r["sport_id"]: r for r in
                    conn.execute("SELECT sport_id, active FROM sport_registry")}
            assert "climb" not in rows and "table_tennis" not in rows   # 无历史 → 删除
            assert rows["run"]["active"] == 1
            st = onboarding.status(conn, cfg)
            assert st["sports"]["declared"] is True
            assert "sports_not_declared" not in st["blocked_reasons"]
            with pytest.raises(ValueError):
                onboarding.save_sport_registry(conn, cfg, sports=[])
            with pytest.raises(ValueError):
                onboarding.save_sport_registry(conn, cfg, sports=[
                    {"sport_id": "run", "family": "not_a_family"}])
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_complete_onboarding_requires_fields_then_succeeds():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            r = onboarding.complete_onboarding(conn, cfg)
            assert r["error"] == "E_MISSING_FIELDS"
            _add_profile(conn)
            r = onboarding.complete_onboarding(conn, cfg)
            assert r["error"] == "E_NO_SPORTS"
            _declare_sports(conn, cfg)
            r = onboarding.complete_onboarding(conn, cfg)
            assert r["ok"] is True
            # 建档完成但还没有训练数据 → 仍不能排课，且要说清还差几天
            assert r["onboarding"]["can_plan"] is False
            assert "还需" in r["message"]
            assert onboarding.status(conn, cfg)["next_question"] is None
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_availability_and_goal():
    tmp = Path(tempfile.mkdtemp(prefix="coach_onb_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _add_profile(conn)
            _declare_sports(conn, cfg)
            out = onboarding.save_availability(
                conn, cfg, timezone="Asia/Shanghai",
                windows=[{"day": "tue", "start": "19:00", "end": "20:30", "venue": "track"},
                         {"day": "sat", "start": "08:00", "end": "10:00"}])
            assert out["timezone"] == "Asia/Shanghai"
            with pytest.raises(ValueError):
                onboarding.save_availability(conn, cfg, windows=[{"day": "tue", "start": "20:00", "end": "19:00"}])
            with pytest.raises(ValueError):
                onboarding.save_availability(conn, cfg, windows=[{"day": "funday", "start": "08:00", "end": "09:00"}])

            g = onboarding.set_goal(conn, cfg, sport_id="run",
                                    goal_text="半马 1:25", goal_date="2099-03-01")
            assert g["updated_profile"] is True          # run 是主项 → 同步到档案
            prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
            assert prof["race_date"] == "2099-03-01"
            with pytest.raises(ValueError):
                onboarding.set_goal(conn, cfg, sport_id="climb", goal_text="x")
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)