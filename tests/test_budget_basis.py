"""warmup 期的周预算基准：用观测周量代替 7×CTL。

问题：CTL 是 EWMA，冷启动期从 0 开始爬。一个已经在跑「8 天 ×160 AU」的人
CTL≈28 → `7×CTL=196 AU`，只相当于他 1.2 天的量；更极端的情形是补录数据
（CTL=8 → 56 AU）。拿这个当周预算，排出来的课表与他的实际训练无关
（实测会压成「25 min 质量课 + 40 min 长距离」，再报一个 over_budget）。

两条触发条件，任一成立改用观测周量（近 N 天实际负荷 ÷ 覆盖天数 × 7）：

1. `warmup`（首个有负荷日 < 28 天）；
2. `7×CTL < 观测周量 × 2/3`（CTL 与「实际在做多少」明显脱节：数据稀疏、补录、换设备）。

反方向不触发：减量/伤停后 CTL 高、近期量低时，`7×CTL` 才是安全上限。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import db as dbmod
from core import onboarding
from core.config import DEFAULTS
from core.daily import observed_weekly_load
from ml.plan_audit import build_plan

ROOT = Path(__file__).resolve().parent.parent


def _fresh_cfg(tmp: Path) -> dict:
    cfg = deepcopy(DEFAULTS)
    cfg["_root"] = str(ROOT)
    cfg["paths"]["db"] = str(tmp / "coach.db")
    dbmod.init_db(cfg)
    return cfg


def _setup(cfg, conn, load_days: int, load_au: float, start: str, every: int = 1):
    onboarding.save_profile(conn, cfg, sex="male", hr_max=190, hr_rest=52, sleep_need_h=7.5)
    onboarding.save_sport_registry(conn, cfg, sports=[
        {"sport_id": "run", "display_name": "跑步", "family": "run_family",
         "role": "primary", "load_path": "srpe", "pattern": "lower_impact",
         "priority": 1, "weekly_sessions_min": 3, "weekly_sessions_max": 5,
         "maintenance_floor_sessions": 3}])
    d0 = date.fromisoformat(start)
    for i in range(load_days):
        d = (d0 + timedelta(days=i * every)).isoformat()
        conn.execute(
            "INSERT INTO activities(source, external_id, start_time, sport_id, "
            "duration_min, rpe, load_final) VALUES('garmin',?,?,'run',40,4,?)",
            (f"e{i}", f"{d} 07:00:00", load_au))
    conn.commit()


def test_observed_weekly_load_math():
    tmp = Path(tempfile.mkdtemp(prefix="coach_budget_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _setup(cfg, conn, 8, 160, "2026-11-22")      # 8 天连续，每天 160
            obs = observed_weekly_load(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert obs["available"] is True
        assert obs["covered_days"] == 8
        assert obs["total_au"] == 1280
        assert obs["weekly_au"] == round(1280 / 8 * 7, 1)   # 1120
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_warmup_uses_observed_budget():
    tmp = Path(tempfile.mkdtemp(prefix="coach_budget_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _setup(cfg, conn, 8, 160, "2026-11-22")
            plan = build_plan(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert "warmup" in plan["engine"]["flags"]
        assert plan["budget_basis"]["basis"] == "observed_warmup"
        assert plan["week"]["week_budget_au"] == 1120
        trace = plan["week"]["au_trace"]
        assert trace["over_budget"] is False
        # 课表要像这个人能做的：不是 25 min 质量课 + 40 min 长距离
        sessions = [s for d in plan["week"]["days"].values() for s in d["sessions"]]
        assert sessions
        assert max(s["planned_min"] for s in sessions) >= 60
        # 单节上限：观测单次 160 AU → 上限 256 AU，不再出现「一节课 520 AU」
        assert max(s["planned_au"] for s in sessions) <= 260
        assert trace["session_cap_applied"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_stale_data_triggers_observed_gap():
    """数据稀疏（8 天但都在 28 天窗口外）→ 无观测值，退回 7×CTL 并标 over_budget。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_budget_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _setup(cfg, conn, 8, 160, "2026-10-01")
            obs = observed_weekly_load(conn, cfg, "2026-11-29")
            plan = build_plan(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert obs["available"] is False
        assert plan["budget_basis"]["basis"] == "ctl"
        assert plan["week"]["au_trace"]["over_budget"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_gap_within_window_uses_observed():
    """28 天内有负荷但很稀疏（每周 2 次，CTL 被压低）→ 用观测周量。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_budget_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            _setup(cfg, conn, 8, 300, "2026-10-20", every=4)   # 每 4 天一次，跨 28 天
            plan = build_plan(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        basis = plan["budget_basis"]
        assert basis["basis"] in ("observed_warmup", "observed_gap")
        assert plan["week"]["week_budget_au"] >= basis["ctl_au"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_detraining_keeps_ctl_budget():
    """反方向：CTL 高、近期量低（减量/伤停）时不能改用观测值放大预算。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_budget_"))
    try:
        cfg = _fresh_cfg(tmp)
        conn = dbmod.get_conn(cfg)
        try:
            d0 = date(2026, 7, 1)
            onboarding.save_profile(conn, cfg, sex="male", hr_max=190, hr_rest=52,
                                    sleep_need_h=7.5)
            onboarding.save_sport_registry(conn, cfg, sports=[
                {"sport_id": "run", "display_name": "跑步", "family": "run_family",
                 "role": "primary", "load_path": "srpe", "pattern": "lower_impact"}])
            # 4 个月每天 500 AU，最后 3 周几乎停训
            for i in range(150):
                d = (d0 + timedelta(days=i)).isoformat()
                au = 500 if i < 129 else 0
                conn.execute(
                    "INSERT INTO activities(source, external_id, start_time, sport_id, "
                    "duration_min, rpe, load_final) VALUES('garmin',?,?,'run',40,4,?)",
                    (f"e{i}", f"{d} 07:00:00", au))
            conn.commit()
            plan = build_plan(conn, cfg, "2026-11-29")
        finally:
            conn.close()
        assert plan["budget_basis"]["basis"] == "ctl", plan["budget_basis"]
        assert plan["week"]["week_budget_au"] == round(7 * plan["engine"]["ctl"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)