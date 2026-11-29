"""去个性化 + R14 可用时段校验。

背景：
1. `db/seed.sql` 曾播种开发者本人的组合（run/climb/table_tennis/strength）与占比，
   于是新用户拿到的是别人的训练结构；提示词首行也写死了「主项跑步，次项攀岩…」。
   现在 seed 只留中性骨架，未声明的项目由 `core/templates.py: _filter_unregistered` 丢弃，
   提示词首行由 `coach/context_builder.py: sport_roles` 渲染。
2. R14 曾经只检查 `venue_need` 是否有窗口，完全没看「这一天有没有空」和「时长够不够」，
   而 `calendar_grid` 长期是 null，等于规则空转。现在接入。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import db as dbmod
from core import onboarding
from core.config import DEFAULTS
from core.engine import validate_week_plan
from core.templates import build_week
from coach.context_builder import sport_roles

ROOT = Path(__file__).resolve().parent.parent


def _fresh_cfg(tmp: Path) -> dict:
    cfg = deepcopy(DEFAULTS)
    cfg["_root"] = str(ROOT)
    cfg["paths"]["db"] = str(tmp / "coach.db")
    dbmod.init_db(cfg)
    return cfg


def _with_db(fn):
    tmp = Path(tempfile.mkdtemp(prefix="coach_pers_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            fn(cfg, conn)
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── 去个性化 ───────────────────────────────────────────────

def test_seed_is_neutral_skeleton():
    def body(cfg, conn):
        rows = {r["sport_id"]: r for r in
                conn.execute("SELECT sport_id, active FROM sport_registry")}
        assert set(rows) == {"run", "strength", "other"}
        flag = conn.execute(
            "SELECT value FROM meta WHERE key='sport_registry_declared'").fetchone()
        assert flag["value"] == "0"          # 新库：未声明
        st = onboarding.status(conn, cfg)
        assert "sports_not_declared" in st["blocked_reasons"]
        assert st["sports"]["declared"] is False
    _with_db(body)


def test_unregistered_slots_turn_into_easy_aerobic():
    """没声明的项目不是「删掉」，而是转成轻松有氧。

    直接删会把预算全推给质量课（实测质量课占 45%），对跑步运动员来说
    那段时间的正确去处是 easy 跑量。
    """
    def body(cfg, conn):
        week = build_week("T1_base", 2400, cfg,
                          registry=[{"sport_id": "run", "active": 1,
                                     "family": "run_family"}])
        sessions = [s for d in week["days"].values() for s in d["sessions"]]
        assert {s["sport_id"] for s in sessions} == {"run"}
        # 力量/攀岩槽位变成轻松跑：RPE 3、时长不超过 60 min、注明来源
        converted = [s for s in sessions if "未声明" in (s.get("notes") or "")]
        assert len(converted) == 4, [s.get("slot") for s in converted]
        for s in converted:
            assert s["planned_rpe"] == 3
            assert s["planned_min"] <= 60
            assert s["planned_au"] == s["planned_rpe"] * s["planned_min"]
        # 没有任何一天被清空（周四本来就是零负荷日）
        assert week["days"]["thu"]["day_type"] == "rest_zero"
        for day in ("mon", "tue", "wed", "fri", "sat", "sun"):
            assert week["days"][day]["sessions"], day
        # 低强度占比明显改善：原来 25%，现在应 >60%
        low = sum(s["planned_au"] for s in sessions if (s.get("planned_rpe") or 0) <= 4)
        total = sum(s["planned_au"] for s in sessions)
        assert low / total > 0.6, (low, total)

        # 模板里原本就有攀岩：不传 registry（未声明）时保持原貌，由门控负责拦住
        raw = build_week("T1_base", 2400, cfg)
        raw_sports = {s["sport_id"] for d in raw["days"].values() for s in d["sessions"]}
        assert "climb" in raw_sports

        # 声明了攀岩就该出现
        both = build_week("T1_base", 2400, cfg,
                          registry=[{"sport_id": "run", "active": 1},
                                    {"sport_id": "climb", "active": 1}])
        both_sports = {s["sport_id"] for d in both["days"].values() for s in d["sessions"]}
        assert "climb" in both_sports and "strength" not in both_sports
    _with_db(body)


def test_sport_roles_rendered_from_registry():
    def body(cfg, conn):
        assert sport_roles(conn) == "主项：跑步；支撑：力量"      # other 不进描述
        onboarding.save_sport_registry(conn, cfg, sports=[
            {"sport_id": "run", "display_name": "跑步", "family": "run_family",
             "role": "primary", "load_path": "srpe", "pattern": "lower_impact",
             "priority": 1}])
        assert sport_roles(conn) == "主项：跑步"
        conn.execute("UPDATE sport_registry SET active=0")
        conn.commit()
        assert "尚未声明" in sport_roles(conn)
    _with_db(body)


def test_prompt_first_line_has_no_dev_sports():
    tpl = (ROOT / "coach" / "system_prompt.md.j2").read_text(encoding="utf-8")
    first = tpl.splitlines()[0]
    assert "{{SPORT_ROLES}}" in first
    for dev_sport in ("攀岩", "乒乓球"):
        assert dev_sport not in first


# ── R14：可用时段校验 ──────────────────────────────────────

_CFG = deepcopy(DEFAULTS)


def _week(day: str, minutes: int, venue=None) -> dict:
    return {day: {"day_type": "single", "sessions": [
        {"slot": "primary_easy", "sport_id": "run", "planned_au": 180,
         "planned_rpe": 3, "planned_min": minutes, "venue_need": venue}]}}


def _r14(results):
    return [r for r in results if r["rule"] == "R14"]


def test_r14_skipped_when_no_availability():
    """没填可用时段 ≠ 没时间：不能凭空报警。"""
    assert _r14(validate_week_plan(_week("mon", 60), {}, _CFG)) == []


def test_r14_day_without_window():
    ctx = {"calendar_grid": {"windows": [
        {"day": "tue", "start": "19:00", "end": "20:30"}]}}
    hits = _r14(validate_week_plan(_week("mon", 60), ctx, _CFG))
    assert hits and "没有这一天" in hits[0]["evidence"]


def test_r14_duration_exceeds_window():
    ctx = {"calendar_grid": {"windows": [
        {"day": "mon", "start": "19:00", "end": "20:00"}]}}
    hits = _r14(validate_week_plan(_week("mon", 90), ctx, _CFG))
    assert hits and "需 90 min" in hits[0]["evidence"]
    # 60 min 能装进 60 min 窗口 → 不报
    assert _r14(validate_week_plan(_week("mon", 60), ctx, _CFG)) == []


def test_r14_venue_scoped_to_the_day():
    ctx = {"calendar_grid": {"windows": [
        {"day": "mon", "start": "18:00", "end": "20:00", "venue": "home_gym"},
        {"day": "wed", "start": "18:00", "end": "20:00", "venue": "track"}]}}
    assert _r14(validate_week_plan(_week("mon", 60, "home_gym"), ctx, _CFG)) == []
    # 场地只在周三有，周一排力量就报（按天判定，不是全周只要有就算通过）
    hits = _r14(validate_week_plan(_week("mon", 60, "climbing_gym"), ctx, _CFG))
    assert hits and "无该场地窗口" in hits[0]["evidence"]


def test_r14_double_day_needs_enough_total_capacity():
    week = {"mon": {"day_type": "double", "sessions": [
        {"slot": "secondary_intensity", "sport_id": "climb", "planned_au": 200,
         "planned_rpe": 7, "planned_min": 80, "venue_need": None},
        {"slot": "primary_easy", "sport_id": "run", "planned_au": 90,
         "planned_rpe": 3, "planned_min": 45, "venue_need": None}]}}
    tight = {"calendar_grid": {"windows": [{"day": "mon", "start": "19:00", "end": "20:00"}]}}
    hits = _r14(validate_week_plan(week, tight, _CFG))
    assert hits and "需 125 min" in hits[0]["evidence"]
    roomy = {"calendar_grid": {"windows": [
        {"day": "mon", "start": "07:00", "end": "08:00"},
        {"day": "mon", "start": "19:00", "end": "21:00"}]}}
    assert _r14(validate_week_plan(week, roomy, _CFG)) == []