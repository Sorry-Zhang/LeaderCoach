from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import db as dbmod

def test_init_21_tables():
    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="coach_test_"))
    try:
        (tmp / "db").mkdir()
        shutil.copy(root / "db" / "schema.sql", tmp / "db" / "schema.sql")
        shutil.copy(root / "db" / "seed.sql", tmp / "db" / "seed.sql")
        cfg = {"_root": str(tmp), "paths": {"db": "db/coach.db"}}
        res = dbmod.init_db(cfg)
        assert res == "ok"

        conn = dbmod.get_conn(cfg)
        names = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        conn.close()
        # v1.7 基础表 21 张 + core/store_ext.py 追加的扩展表
        assert len(names) >= 21, f"预期至少 21 表，实际 {len(names)}"
        for must in ("activities", "activity_splits", "activity_split_detail",
                     "daily_metrics", "plugin_raw", "garmin_metrics"):
            assert must in names, f"缺少表 {must}"

        assert dbmod.check_version(cfg) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def test_audit_append_only():
    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="coach_test_"))
    try:
        (tmp / "db").mkdir()
        shutil.copy(root / "db" / "schema.sql", tmp / "db" / "schema.sql")
        shutil.copy(root / "db" / "seed.sql", tmp / "db" / "seed.sql")
        cfg = {"_root": str(tmp), "paths": {"db": "db/coach.db"}}
        dbmod.init_db(cfg)
        conn = dbmod.get_conn(cfg)
        dbmod.audit(conn, "test", "cli", {}, "ok", "ok")
        try:
            conn.execute("UPDATE audit_log SET result_status='x'")
            conn.commit()
            raised = False
        except sqlite3.IntegrityError:
            raised = True
        assert raised, "audit_log UPDATE 应被 ABORT"
        conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n全部 {len(fns)} 项通过")


def test_mcp_tools_all_registered():
    """FastMCP 会扫描装饰器下方紧邻的函数；若把 helper 放在 @mcp.tool() 下面，
    它会被当成工具注册，而真正的工具反而丢失（曾发生：log_subjective 消失、
    多出一个 _normalize_sleep_feel）。这里锁定工具清单与辅助函数边界。"""
    import asyncio
    from mcp_server.tools import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    must = {
        "get_daily_brief", "get_week_plan", "get_plan_vs_actual", "get_sync_status",
        "sync_garmin", "get_sleep_detail", "get_activities", "get_activity_detail",
        "get_grade_analysis", "get_strength_history", "get_cycle_status",
        "get_audit_log", "get_learning_status", "log_subjective", "log_strength",
        "log_activity_rpe", "log_body_metrics", "log_cycle_period", "log_cycle_daily",
        "log_injury", "save_week_plan", "activate_week_plan",
        # 冷启动建档通道（core/onboarding.py）
        "get_onboarding_state", "save_athlete_profile",
        "save_sport_registry", "save_availability", "set_goal",
        "complete_onboarding",
    }
    assert must <= names, f"缺失工具：{sorted(must - names)}"
    leaked = {n for n in names if n.startswith("_")}
    assert not leaked, f"辅助函数被误注册为工具：{sorted(leaked)}"
    assert len(names) == 28, f"工具数应为 28，实际 {len(names)}：{sorted(names)}"

def test_reconcile_stale_sync_jobs():
    """进程中途退出会留下永久 running 的僵尸 job；回收逻辑必须把它收成 interrupted，
    但正在本进程里跑的 job（在内存表中）不能被误杀。"""
    from datetime import datetime, timedelta
    from mcp_server import tools as tmod

    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="coach_job_"))
    try:
        (tmp / "db").mkdir()
        shutil.copy(root / "db" / "schema.sql", tmp / "db" / "schema.sql")
        shutil.copy(root / "db" / "seed.sql", tmp / "db" / "seed.sql")
        cfg = {"_root": str(tmp), "paths": {"db": "db/coach.db"}}
        dbmod.init_db(cfg)
        conn = dbmod.get_conn(cfg)
        try:
            old = (datetime.now() - timedelta(days=2)).isoformat(timespec="seconds")
            fresh = datetime.now().isoformat(timespec="seconds")
            live = "sync-LIVE"
            with tmod._SYNC_LOCK:
                tmod._SYNC_JOBS[live] = {"job_id": live, "status": "running", "started_at": old}
            try:
                conn.executemany(
                    "INSERT INTO sync_jobs(job_id,status,started_at) VALUES(?,?,?)",
                    [("sync-ZOMBIE", "running", old),
                     (live, "running", old),
                     ("sync-NEW", "running", fresh),
                     ("sync-OLD-DONE", "done", old)])
                conn.commit()
                assert tmod._reconcile_sync_jobs(conn) == 1
                st = {r["job_id"]: r["status"] for r in conn.execute("SELECT job_id,status FROM sync_jobs")}
                assert st["sync-ZOMBIE"] == "interrupted"
                assert st[live] == "running", "内存中仍在运行的 job 被误杀"
                assert st["sync-NEW"] == "running", "刚启动的 job 被误杀"
                assert st["sync-OLD-DONE"] == "done"
                # 幂等：再跑一次不应该改动任何行
                assert tmod._reconcile_sync_jobs(conn) == 0
            finally:
                with tmod._SYNC_LOCK:
                    tmod._SYNC_JOBS.pop(live, None)
            # 进程退出（内存表丢失）后，同一行才应该被回收
            assert tmod._reconcile_sync_jobs(conn) == 1
            st = {r["job_id"]: r["status"] for r in conn.execute("SELECT job_id,status FROM sync_jobs")}
            assert st[live] == "interrupted"
        finally:
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_running_sync_job_has_live_elapsed():
    """running 的任务必须报「已经跑了多久」，否则调用方无法区分正常慢与卡死。
    （实测因此误判过：3 分钟就正常完成的同步被说成「卡住、插件登录失效」。）"""
    from datetime import datetime, timedelta
    from mcp_server.tools import _sync_job_summary

    started = (datetime.now() - timedelta(seconds=45)).isoformat(timespec="seconds")
    item = _sync_job_summary({"job_id": "t1", "status": "running", "started_at": started})
    assert item["elapsed_s"] is not None
    assert 40 <= item["elapsed_s"] <= 120


def test_sync_status_does_not_write_during_sync():
    """get_sync_status 曾经内部调 build_daily_brief → compute_engine_daily（写库），
    同步进行中会 database is locked。改为只读统计后不应再有写操作。"""
    import inspect
    from mcp_server import tools as T

    src = inspect.getsource(T.get_sync_status)
    # 只看代码行，忽略注释（注释里会提到这个函数名）
    code_lines = [ln for ln in src.splitlines()
                  if not ln.lstrip().startswith("#")]
    assert not any("build_daily_brief(" in ln for ln in code_lines), \
        "状态接口不应调用会写库的 build_daily_brief"
    assert any("logging_stats(" in ln for ln in code_lines)


def test_logging_stats_matches_daily_brief():
    """两个接口的 logging 统计必须同源，避免 streak/last_input 口径不一致。"""
    import shutil
    import tempfile
    from pathlib import Path
    from core import daily as dm
    from core import db as dbmod
    from core.config import load_config

    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="coach_log_"))
    (tmp / "db").mkdir()
    shutil.copy(root / "db" / "schema.sql", tmp / "db" / "schema.sql")
    shutil.copy(root / "db" / "seed.sql", tmp / "db" / "seed.sql")
    base = load_config()
    cfg = {**base, "_root": str(tmp), "paths": dict(base["paths"], db="db/coach.db")}
    dbmod.init_db(cfg)
    conn = dbmod.get_conn(cfg)
    try:
        d = "2026-11-20"
        conn.execute("INSERT INTO subjective(date, soreness, sleep_feel) VALUES(?,?,?)",
                     (d, 5, 3))
        conn.commit()
        light = dm.logging_stats(conn, cfg, d)
        assert light["last_input"] == d
        assert light["subjective_streak_days"] == 1
        assert "escalation_level" in light
    finally:
        conn.close()


def test_store_ext_ensure_swallows_lock_error():
    """同步占写锁时，建表/迁移拿不到锁不应阻断"打开连接"，
    否则只读接口（get_sync_status 等）也会跟着报 database is locked。"""
    import sqlite3
    from core import store_ext

    class FakeLocked:
        def execute(self, sql):
            raise sqlite3.OperationalError("database is locked")

        def commit(self):
            pass

        def rollback(self):
            pass

    store_ext._ENSURED.clear()
    store_ext.ensure(FakeLocked())  # 不应抛异常


def test_store_ext_ensure_runs_once_per_process():
    """DDL + 迁移每个进程只该跑一次；每次连接都建表会反复抢写锁。"""
    from core import store_ext

    calls = []

    class Cur(list):
        """能当可迭代对象用，也能 fetchone（代码里两种写法都有）。"""
        def fetchone(self):
            return self[0] if self else None

    class Fake:
        def execute(self, sql):
            if sql.startswith("PRAGMA database_list"):
                return Cur([(0, "main", "C:/tmp/ensure_test.db")])
            if "sqlite_master" in sql:      # 模拟核心表已就绪
                return Cur([(3,)])
            if sql.startswith("PRAGMA table_info"):
                return Cur([])
            calls.append(sql)
            return Cur([])

        def commit(self):
            pass

        def rollback(self):
            pass

    store_ext._ENSURED.clear()
    store_ext.ensure(Fake())
    first = len(calls)
    assert first > 0, "首次应执行建表语句"
    store_ext.ensure(Fake())
    assert len(calls) == first, "第二次连接不应重复执行 DDL"


def test_audit_does_not_break_tool_on_lock():
    """审计是旁路记录，写不进去不能让工具调用失败。"""
    import sqlite3
    from mcp_server import tools as T

    class FakeConn:
        def execute(self, *a, **k):
            raise sqlite3.OperationalError("database is locked")

        def rollback(self):
            pass

    T._audit(FakeConn(), "x", {}, "ok", "s")  # 不应抛异常


def _tmp_cfg():
    import shutil
    import tempfile
    from pathlib import Path
    from core import db as dbmod
    from core.config import load_config

    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="coach_streak_"))
    (tmp / "db").mkdir()
    shutil.copy(root / "db" / "schema.sql", tmp / "db" / "schema.sql")
    shutil.copy(root / "db" / "seed.sql", tmp / "db" / "seed.sql")
    base = load_config()
    cfg = {**base, "_root": str(tmp), "paths": dict(base["paths"], db="db/coach.db")}
    dbmod.init_db(cfg)
    return cfg, dbmod.get_conn(cfg)


def test_streak_ignores_backfilled_rows():
    """连续记录天数只算当天真实记录：补录能把数据补上，补不上「当天没记」。"""
    from core import daily, store

    cfg, conn = _tmp_cfg()
    try:
        # 连续 5 天都有行，但只有最后 2 天是当天记的
        for d in ("2026-11-21", "2026-11-22", "2026-11-23"):
            conn.execute(
                "INSERT INTO subjective(date, soreness, sleep_feel, source) VALUES(?,?,?,?)",
                (d, 3, 3, "backfill"))
        for d in ("2026-11-24", "2026-11-25"):
            conn.execute(
                "INSERT INTO subjective(date, soreness, sleep_feel, source) VALUES(?,?,?,?)",
                (d, 3, 3, "user"))
        conn.commit()
        assert daily._streak_days(conn, "2026-11-25", user_only=True) == 2
        assert daily._streak_days(conn, "2026-11-25", user_only=False) == 5
    finally:
        conn.close()


def test_streak_broken_by_missing_day():
    from core import daily

    cfg, conn = _tmp_cfg()
    try:
        for d in ("2026-11-23", "2026-11-25"):
            conn.execute(
                "INSERT INTO subjective(date, soreness, sleep_feel, source) VALUES(?,?,?,?)",
                (d, 3, 3, "user"))
        conn.commit()
        assert daily._streak_days(conn, "2026-11-25") == 1
    finally:
        conn.close()


def test_upsert_subjective_marks_backfill_for_past_date():
    """给过去的日期写记录应标 backfill，不能当成「当天记录了」。"""
    import datetime
    from core import store

    cfg, conn = _tmp_cfg()
    try:
        today = datetime.date.today()
        past = (today - datetime.timedelta(days=3)).isoformat()
        store.upsert_subjective(conn, past, 3, 3, "补录", False)
        src = conn.execute("SELECT source FROM subjective WHERE date=?", (past,)).fetchone()[0]
        assert src == "backfill"

        store.upsert_subjective(conn, today.isoformat(), 3, 3, "当天", False)
        src = conn.execute("SELECT source FROM subjective WHERE date=?",
                           (today.isoformat(),)).fetchone()[0]
        assert src == "user"
    finally:
        conn.close()


def test_backfill_does_not_downgrade_user_record():
    """同一天先当天记录、后被补录覆盖时，来源应保持 user。"""
    import datetime
    from core import store

    cfg, conn = _tmp_cfg()
    try:
        today = datetime.date.today().isoformat()
        store.upsert_subjective(conn, today, 3, 3, "当天", False, source="user")
        store.upsert_subjective(conn, today, 4, 4, "后改", False, source="backfill")
        src = conn.execute("SELECT source FROM subjective WHERE date=?", (today,)).fetchone()[0]
        assert src == "user"
    finally:
        conn.close()


def test_logging_stats_exposes_both_streaks():
    from core import daily

    cfg, conn = _tmp_cfg()
    try:
        conn.execute("INSERT INTO subjective(date, soreness, sleep_feel, source) "
                     "VALUES('2026-11-25',3,3,'user')")
        conn.commit()
        st = daily.logging_stats(conn, cfg, "2026-11-25")
        assert st["subjective_streak_days"] == 1
        assert st["subjective_streak_days_any"] == 1
        assert "subjective_days_backfilled" in st
        assert "streak_note" in st
    finally:
        conn.close()
