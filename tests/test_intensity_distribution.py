"""R7：低强度时间占比——阈值按周预算分档，并据此调节训练内容。

原来的 R7 是「低强度**负荷**占比 ≥75%」的固定阈值：
- 负荷口径下 45 min @ RPE 8 = 360 AU，等于 120 min @ RPE 3，按负荷算几乎永远不达标；
- 分母里混入了攀岩/力量（RPE 5–8），而这些项目本来就不属于极化分布的讨论范围；
- 固定 75% 也不区分训练量：500 AU 的新手和 2500 AU 的运动员不该同一个要求。

现在：只统计耐力项目（run_family）、按**时间**算占比、目标按周预算分档，
并且计划生成阶段就把「高强度课压到下限 → 余量换成轻松时长」做掉。
"""
from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import DEFAULTS
from core.engine import validate_week_plan
from core.templates import low_time_target, rebalance_intensity, session_au

ROOT = Path(__file__).resolve().parent.parent
_CFG = deepcopy(DEFAULTS)
_CFG["_root"] = str(ROOT)


def _ses(sport, rpe, minutes, slot="primary_easy", venue=None):
    return {"slot": slot, "sport_id": sport, "planned_rpe": rpe,
            "planned_min": minutes, "planned_au": rpe * minutes,
            "venue_need": venue}


def _week(*sessions):
    return {"mon": {"day_type": "single", "sessions": list(sessions)}}


def _invariant(days):
    for d in days.values():
        for s in d.get("sessions") or []:
            if s.get("planned_rpe") and s.get("planned_min"):
                assert s["planned_au"] == s["planned_rpe"] * s["planned_min"], s


# ── 阈值分档 ───────────────────────────────────────────────

def test_target_tiers_follow_weekly_budget():
    assert low_time_target(300, _CFG)["target"] == 0.65
    assert low_time_target(900, _CFG)["target"] == 0.70
    assert low_time_target(1700, _CFG)["target"] == 0.75
    assert low_time_target(2500, _CFG)["target"] == 0.80
    # 配置可覆盖
    cfg = deepcopy(_CFG)
    cfg["validation"]["low_intensity_time_targets"] = [[1000, 0.6]]
    assert low_time_target(900, cfg)["target"] == 0.6
    assert low_time_target(5000, cfg)["target"] == 0.6      # 超出最高档 → 用最高档


# ── 内容调节 ───────────────────────────────────────────────

def test_rebalance_trims_quality_and_adds_easy_time():
    days = _week(_ses("run", 8, 60, "primary_quality"))
    days["mon"]["sessions"].append(_ses("run", 3, 30))
    days["tue"] = {"day_type": "rest_zero", "sessions": []}
    budget = 1000
    before_low = 30 / 90
    meta = rebalance_intensity(days, budget, _CFG, endurance_sports=("run",))
    _invariant(days)
    assert meta["target"] == 0.70
    assert meta["after_share"] > before_low
    assert meta["trimmed"], meta
    # 质量课被压到下限 25 min，轻松课被拉长
    q = next(s for s in days["mon"]["sessions"] if s["slot"] == "primary_quality")
    e = next(s for s in days["mon"]["sessions"] if s["slot"] == "primary_easy")
    assert q["planned_min"] == 25
    assert e["planned_min"] > 30
    # 不超预算太多（允许 5% 的取整误差）
    total = sum(session_au(s) for d in days.values() for s in d["sessions"])
    assert total <= budget * 1.05


def test_rebalance_ignores_non_endurance_sports():
    """攀岩/力量不进分母，也不被改动。"""
    days = {"mon": {"day_type": "double", "sessions": [
        _ses("climb", 7, 90, "secondary_intensity"),
        _ses("run", 3, 30)]}}
    meta = rebalance_intensity(days, 1000, _CFG, endurance_sports=("run",))
    climb = next(s for s in days["mon"]["sessions"] if s["sport_id"] == "climb")
    assert climb["planned_min"] == 90          # 一动没动
    # 耐力部分只有一节轻松跑 → 分母=100% 低强度，目标已满足；攀岩不参与计算
    assert meta["after_share"] == 1.0
    assert meta["met"] is True


def test_rebalance_met_when_enough_easy_room():
    days = {"mon": {"day_type": "single", "sessions": [_ses("run", 8, 50, "primary_quality")]},
            "tue": {"day_type": "single", "sessions": [_ses("run", 3, 40)]},
            "sun": {"day_type": "single", "sessions": [_ses("run", 4, 60, "primary_long")]}}
    meta = rebalance_intensity(days, 600, _CFG, endurance_sports=("run",))
    _invariant(days)
    # 600 AU → 目标 65%
    assert meta["target"] == 0.65
    assert meta["after_share"] >= 0.65, meta
    assert meta["met"] is True


# ── 校验器 R7 ──────────────────────────────────────────────

def test_r7_uses_time_share_and_endurance_only():
    # 耐力课：质量 60 min @ RPE 8 + 轻松 30 min @ RPE 3 → 低强度时间 33%
    week = _week(_ses("run", 8, 60, "primary_quality"), _ses("run", 3, 30))
    ctx = {"weekly_budget_au": 1700, "endurance_sports": ["run"]}
    hits = [r for r in validate_week_plan(week, ctx, _CFG) if r["rule"] == "R7"]
    assert hits and "33%" in hits[0]["evidence"]
    assert "75%" in hits[0]["evidence"]           # 1700 AU 档

    # 攀岩再高也不进分母：把攀岩塞进来，结论不变
    week2 = _week(_ses("climb", 7, 120, "secondary_intensity"),
                  _ses("run", 8, 60, "primary_quality"), _ses("run", 3, 30))
    hits2 = [r for r in validate_week_plan(week2, ctx, _CFG) if r["rule"] == "R7"]
    assert hits2 and "33%" in hits2[0]["evidence"]


def test_r7_silent_when_meeting_target():
    week = _week(_ses("run", 8, 30, "primary_quality"), _ses("run", 3, 90))
    ctx = {"weekly_budget_au": 1700, "endurance_sports": ["run"]}
    assert not [r for r in validate_week_plan(week, ctx, _CFG) if r["rule"] == "R7"]


def test_r7_target_changes_with_budget():
    week = _week(_ses("run", 8, 25, "primary_quality"), _ses("run", 3, 60))
    # 低强度时间 = 60/85 = 71%
    low_ctx = {"weekly_budget_au": 500, "endurance_sports": ["run"]}   # 目标 65%
    high_ctx = {"weekly_budget_au": 3000, "endurance_sports": ["run"]}  # 目标 80%
    assert not [r for r in validate_week_plan(week, low_ctx, _CFG) if r["rule"] == "R7"]
    hits = [r for r in validate_week_plan(week, high_ctx, _CFG) if r["rule"] == "R7"]
    assert hits and "80%" in hits[0]["evidence"]

# ── R1：单日负荷占周预算的上限 ───────────────────────────────

def test_r1_uses_week_budget_share():
    """单日不得超过周预算的 45%（能容纳长距离，又拦得住「一天跑完整周」）。"""
    big = _week(_ses("run", 8, 100, "primary_quality"))       # 800 AU
    ctx = {"weekly_budget_au": 1000, "endurance_sports": ["run"]}
    hits = [r for r in validate_week_plan(big, ctx, _CFG) if r["rule"] == "R1"]
    assert hits and "800.0 AU > 450.0 AU" in hits[0]["evidence"]

    ok = _week(_ses("run", 4, 100, "primary_long"))            # 400 AU ≤ 450
    assert not [r for r in validate_week_plan(ok, ctx, _CFG) if r["rule"] == "R1"]


def test_r1_falls_back_to_chronic_without_budget():
    week = _week(_ses("run", 8, 60, "primary_quality"))        # 480 AU
    ctx = {"chronic_load": 100}                                # 100×2.0 = 200
    hits = [r for r in validate_week_plan(week, ctx, _CFG) if r["rule"] == "R1"]
    assert hits and "480.0 AU > 200.0 AU" in hits[0]["evidence"]
