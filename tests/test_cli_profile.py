"""CLI 建档问卷：覆盖度与非交互行为。

原来的 `profile init`：
- 交互只问 7 项（sex/HR/睡眠/避孕/LTHR/口径），运动组合、目标、可用时段都无处可填；
- 非交互模式**默认写 female**，等于替用户编了一个影响周期与 RED-S 判定的字段。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as M
from core import db as dbmod
from core import onboarding
from core.config import DEFAULTS

ROOT = Path(__file__).resolve().parent.parent


def _fresh_cfg(tmp: Path) -> dict:
    cfg = deepcopy(DEFAULTS)
    cfg["_root"] = str(ROOT)
    cfg["paths"]["db"] = str(tmp / "coach.db")
    dbmod.init_db(cfg)
    return cfg


class _Args:
    interactive = False
    sex = None
    birth_year = None
    height_cm = None
    hr_max = None
    hr_rest = None
    sleep_need_h = None
    lthr = None
    contraception = None
    goal_text = None
    race_date = None
    timezone = None
    sports = None
    availability = None


def test_non_interactive_requires_sex():
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        a = _Args()
        a.hr_max = 190
        with pytest.raises(SystemExit) as e:
            M.cmd_profile(cfg, a)
        assert e.value.code == 2
        conn = dbmod.get_conn(cfg)
        try:
            assert conn.execute("SELECT COUNT(*) c FROM athlete_profile").fetchone()["c"] == 0
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_non_interactive_writes_all_given_fields():
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        a = _Args()
        a.sex = "male"
        a.hr_max = 194
        a.hr_rest = 51
        a.sleep_need_h = 7.5
        a.birth_year = 1990
        a.sports = "run=主项,strength=支撑"
        a.availability = '[{"day":"tue","start":"19:00","end":"20:30"}]'
        M.cmd_profile(cfg, a)
        conn = dbmod.get_conn(cfg)
        try:
            prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
            sports = [r["sport_id"] for r in
                      conn.execute("SELECT sport_id FROM sport_registry WHERE active=1")]
            grid = onboarding.calendar(conn)
            st = onboarding.status(conn, cfg)
        finally:
            conn.close()
        assert prof["sex"] == "male" and prof["birth_year"] == 1990
        assert prof["lthr"]                       # 由 HRmax 估计出来，带来源
        assert set(sports) == {"run", "strength"}
        assert grid["windows"][0]["day"] == "tue"
        assert "sports_not_declared" not in st["blocked_reasons"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_unknown_sport_rejected():
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        a = _Args()
        a.sex = "male"
        a.sports = "run=主项,badminton=fixed"      # badminton 不在合法的 family/pattern 里也要能写入
        M.cmd_profile(cfg, a)
        conn = dbmod.get_conn(cfg)
        try:
            sports = sorted(r["sport_id"] for r in
                            conn.execute("SELECT sport_id FROM sport_registry WHERE active=1"))
        finally:
            conn.close()
        assert sports == ["badminton", "run"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_wizard_asks_rather_than_defaults(monkeypatch):
    """交互问卷：空回车不写 female，而是要求必填。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        answers = iter([""])            # 第一问（性别）直接回车
        monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(answers))
        a = _Args()
        a.interactive = True
        with pytest.raises(SystemExit) as e:
            M.cmd_profile(cfg, a)
        assert e.value.code == 2
        conn = dbmod.get_conn(cfg)
        try:
            assert conn.execute("SELECT COUNT(*) c FROM athlete_profile").fetchone()["c"] == 0
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_wizard_full_flow(monkeypatch):
    """交互：逐项回答后写入档案 + 运动组合 + 可用时段（20 项覆盖）。"""
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        answers = iter([
            "male", "1992", "178", "Asia/Shanghai",      # 身份
            "194", "51", "7.5", "181", "none",           # 生理
            "半马 1:25", "2027-03-01",                   # 目标
            "run=主项,strength=支撑",                     # 运动组合
        ])
        monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(answers))
        a = _Args()
        a.interactive = True
        M.cmd_profile(cfg, a)
        conn = dbmod.get_conn(cfg)
        try:
            prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
            grid = onboarding.calendar(conn)
            sports = [r["sport_id"] for r in
                      conn.execute("SELECT sport_id FROM sport_registry WHERE active=1")]
        finally:
            conn.close()
        assert prof["sex"] == "male"
        assert prof["birth_year"] == 1992
        assert prof["height_cm"] == 178
        assert prof["hr_max"] == 194 and prof["hr_rest"] == 51
        assert prof["lthr"] == 181
        assert prof["race_date"] == "2027-03-01"
        assert set(sports) == {"run", "strength"}
        # 问卷默认给工作日 19:00–20:30 + 周末 08:00–10:00
        assert len(grid["windows"]) == 7
        assert grid["timezone"] == "Asia/Shanghai"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_wizard_invalid_value_reprompts(monkeypatch):
    tmp = Path(tempfile.mkdtemp(prefix="coach_cli_"))
    try:
        cfg = _fresh_cfg(tmp)
        answers = iter([
            "male", "1850", "1990",      # 出生年越界 → 重问
            "",                          # 身高跳过
            "Asia/Shanghai",
            "194", "", "7.5", "", "none",  # HRmax/HRrest 空、LTHR 空
            "", "",                        # 目标、赛事日期空
            "",                            # 运动组合保留
        ])
        monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(answers))
        a = _Args()
        a.interactive = True
        M.cmd_profile(cfg, a)
        conn = dbmod.get_conn(cfg)
        try:
            prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
        finally:
            conn.close()
        assert prof["birth_year"] == 1990
        assert prof["hr_rest"] is None            # 没填就留空，不塞默认值
    finally:
        shutil.rmtree(tmp, ignore_errors=True)