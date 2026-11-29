"""时长与负荷的唯一口径：AU = RPE × 分钟（sRPE）。

问题：模板写死 `planned_min`（周日的 110 min 长距离），而 `planned_au` 来自
`周预算 × pct`。两个数字各自演化，于是空库能出现「110 min / AU 11」——
时长与负荷讲的不是同一个人。

现在：模板的分钟是训练设计（单次课该多长），AU 由 sRPE 算出；周预算
（7×CTL×modifier）是**上限**：模板周量超预算时等比压缩时长，压到槽位下限
就不再压，改为按「支撑 → 次要 → 第 2 次质量课 → 轻松跑」降课。
任何情况下都保持 `planned_au == planned_rpe × planned_min`。
"""
from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import DEFAULTS
from core.templates import (
    FLOOR_MIN, SLOT_FLOOR, build_week, load_templates, scale_week_to_budget,
)

ROOT = Path(__file__).resolve().parent.parent
_CFG = deepcopy(DEFAULTS)
_CFG["_root"] = str(ROOT)


def _sessions(days):
    return [s for d in days.values() for s in d.get("sessions") or []]


def _floor(s) -> int:
    return SLOT_FLOOR.get(s.get("slot"), FLOOR_MIN.get(s.get("sport_id"), 20))


def _assert_invariant(days, tolerance=1):
    for s in _sessions(days):
        rpe = s.get("planned_rpe")
        mins = s.get("planned_min")
        au = s.get("planned_au")
        if not rpe or not mins:
            continue
        assert au == rpe * mins, f"AU≠RPE×min: {s.get('slot')} {au} vs {rpe}×{mins}"


def test_template_output_matches_srpe_at_normal_budget():
    """CTL 240 的预算（7×240=1680）：缩放后每个 session 仍然 AU=RPE×min。"""
    for tid in ("T1_base", "T2_progress", "T3_deload", "T5_taper"):
        week = build_week(tid, 1680, _CFG)
        _assert_invariant(week["days"])
        total = sum(s.get("planned_au") or 0 for s in _sessions(week["days"]))
        # 预算是 week_budget_au（已含模板 modifier），不是入参本身
        assert total <= week["week_budget_au"] * 1.05, (tid, total, week["week_budget_au"])
        assert week["au_trace"]["planned_au_total"] == total


def test_low_baseline_shrinks_then_drops_sessions():
    """空库/新手（CTL 很小）：不是硬塞 110 min，而是压时长 → 降课。"""
    week = build_week("T1_base", 300, _CFG)
    sessions = _sessions(week["days"])
    _assert_invariant(week["days"])
    assert week["au_trace"]["compressed"] is True
    assert week["au_trace"]["dropped"], "预算只有 300 AU 时必须降课"
    for s in sessions:
        assert s["planned_min"] >= _floor(s), s
        assert s["planned_min"] <= 110, "压缩后不该还有模板原始时长"
    # 保护项：长距离与至少一节质量课还在
    slots = {s["slot"] for s in sessions}
    assert "primary_long" in slots
    assert "primary_quality" in slots


def test_no_inflation_when_budget_is_large():
    """预算大于模板周量时不放大时长：渐进靠模板选择，不靠拉长单次课。"""
    design = {s["slot"] + str(i): s["planned_min"]
              for i, s in enumerate(_sessions(
                  build_week("T1_base", 99999, _CFG)["days"]))}
    tpl = load_templates(_CFG)["T1_base"]
    template_mins = [s["planned_min"] for d in tpl["days"].values() for s in d["sessions"]]
    assert sorted(design.values()) == sorted(template_mins)


def test_scale_week_to_budget_is_idempotent():
    week = build_week("T1_base", 1680, _CFG)
    first = sum(s.get("planned_au") or 0 for s in _sessions(week["days"]))
    trace = scale_week_to_budget(week["days"], 1680)
    assert sum(s.get("planned_au") or 0 for s in _sessions(week["days"])) == first
    assert trace["compressed"] is False


def test_zero_budget_does_not_divide_by_zero():
    week = build_week("T3_deload", 0, _CFG)
    _assert_invariant(week["days"])
    assert week["au_trace"]["budget_au"] == 0


def test_dropped_days_become_rest_zero():
    week = build_week("T1_base", 250, _CFG)
    for day, d in week["days"].items():
        if not d.get("sessions"):
            assert d["day_type"] == "rest_zero", day
        elif len(d["sessions"]) == 1 and d["day_type"] == "double":
            raise AssertionError(f"{day} 单课却仍是 double")