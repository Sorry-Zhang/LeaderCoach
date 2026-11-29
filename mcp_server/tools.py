from __future__ import annotations

import json
import sqlite3
import sys
import threading
import uuid
from datetime import date, datetime, timedelta
from typing import Optional

from mcp.server.fastmcp import FastMCP

from core import db as dbmod
from core import onboarding
from core import store
from core import daily as dailymod
from core import learning
from core import cycle as cyclemod
from core.config import load_config, get as cfg_get
from core.engine import compute_fitness, compute_acwr
from . import confirm as confirmmod
from . import notify as notifymod

mcp = FastMCP(
    "garmin-coach",
    instructions="佳明运动手表 AI 教练：数据驱动，不虚构数字，写操作受确认协议约束。",
)

_cfg = load_config()
_store = confirmmod.PendingStore(_cfg)

def _conn():
    return dbmod.get_conn(_cfg)

def _src(cfg: dict | None = None) -> str:
    """当前生效数据源（[source] active）。"""
    return dbmod.active_source(cfg or _cfg)

def _audit(conn, tool, params, status, summary):
    """写审计日志。审计是旁路记录，写不进去也不该让工具调用失败——
    同步占着写锁时它曾经把 get_daily_brief 整个拖崩。"""
    try:
        dbmod.audit(conn, tool, "chat", params, status, summary)
    except sqlite3.OperationalError as e:
        if "locked" not in str(e).lower():
            raise
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        print(f"[warn] 审计日志写入跳过（数据库忙）：{tool} {status}", file=sys.stderr)

def _upgrade_s2(conn) -> bool:
    row = conn.execute("SELECT value FROM meta WHERE key='red_s_state'").fetchone()
    if row and row["value"] == "active":
        return True
    row = conn.execute(
        "SELECT 1 FROM injury_history WHERE status IN ('active','restricted') LIMIT 1").fetchone()
    return row is not None

def _recent_forecast(conn) -> list[str]:
    row = conn.execute(
        "SELECT gates_triggered FROM engine_daily ORDER BY date DESC LIMIT 1").fetchone()
    if not row or not row["gates_triggered"]:
        return []
    try:
        return [g["gate"] for g in json.loads(row["gates_triggered"])]
    except Exception:
        return []

def _ctl_now(conn) -> float:
    row = conn.execute("SELECT ctl FROM engine_daily ORDER BY date DESC LIMIT 1").fetchone()
    if row and row["ctl"] is not None:
        return row["ctl"]
    return 0.0

def _validation_ctx(conn, week_start: str) -> dict:
    d = date.fromisoformat(week_start)
    end = d + timedelta(days=6)
    ctl = _ctl_now(conn)
    # 单日上限必须与「排课用的预算基准」一致，否则 warmup 的课表会被 R1 判成超限
    # （CTL=28 → 单日上限 ≈42 AU，而用户实际一节就是 520 AU）。
    flags_row = conn.execute(
        "SELECT flags FROM engine_daily WHERE source=? ORDER BY date DESC LIMIT 1",
        (_src(),)).fetchone()
    flags = []
    if flags_row and flags_row["flags"]:
        try:
            flags = json.loads(flags_row["flags"])
        except ValueError:
            flags = []
    weekly_budget, basis = dailymod.week_budget(conn, _cfg, week_start, ctl, flags)
    chronic_load = round(weekly_budget / 7.0, 2) if weekly_budget else ctl
    prev = 0.0
    rows = conn.execute(
        "SELECT COALESCE(SUM(load_final),0) s FROM activities WHERE source=? "
        "AND substr(start_time,1,10) >= ? AND substr(start_time,1,10) < ?",
        (_src(), (d - timedelta(days=7)).isoformat(), week_start)).fetchone()
    prev += rows["s"] or 0
    rows = conn.execute(
        "SELECT COALESCE(SUM(srpe_au),0) s FROM strength_sessions WHERE date >= ? AND date < ?",
        ((d - timedelta(days=7)).isoformat(), week_start)).fetchone()
    prev += rows["s"] or 0
    cut = conn.execute("SELECT value FROM meta WHERE key='cut_mode'").fetchone()
    cut_mode = bool(cut and cut["value"] == "1")
    inj = {}
    for r in conn.execute(
            "SELECT constraint_json FROM injury_history WHERE status IN ('active','restricted')").fetchall():
        if r["constraint_json"]:
            try:
                inj.update(json.loads(r["constraint_json"]))
            except Exception:
                pass
    meso = {r["sport_id"]: r["mesocycle_state"] for r in conn.execute(
        "SELECT sport_id, mesocycle_state FROM sport_registry WHERE active=1").fetchall()}
    floor = {r["sport_id"]: r["maintenance_floor_sessions"] for r in conn.execute(
        "SELECT sport_id, maintenance_floor_sessions FROM sport_registry "
        "WHERE active=1 AND maintenance_floor_sessions IS NOT NULL").fetchall()}
    acwr = None
    row = conn.execute("SELECT acwr FROM engine_daily ORDER BY date DESC LIMIT 1").fetchone()
    if row:
        acwr = row["acwr"]
    from core.engine import acwr_band
    band = acwr_band(acwr, _cfg) if acwr is not None else "green"
    return {
        "chronic_load": chronic_load, "chronic_basis": basis["basis"],
        "weekly_budget_au": weekly_budget,
        "prev_week_load": round(prev, 1), "cut_mode": cut_mode,
        "forecast_hits": _recent_forecast(conn), "acwr_band": band, "acwr": acwr,
        "injury_constraints": inj, "mesocycle_states": meso, "maintenance_floor": floor,
        # R7：只统计耐力项目的时间占比
        "endurance_sports": [r["sport_id"] for r in conn.execute(
            "SELECT sport_id FROM sport_registry WHERE active=1 AND family='run_family'")] or ["run"],
        # R14：每周可用时段（未填时为空 dict，校验器据此跳过）
        "calendar_grid": onboarding.calendar(conn),
        "template_target_au": None, "week_index_in_block": None, "block_reduced": False,
        "cycle_heavy_flow_dates": set(), "history_heavy_cramps": False,
        "below_floor_prev_week": False, "forecast_load_reduced": False,
    }

@mcp.tool()
def get_daily_brief(date: Optional[str] = None) -> dict:
    """当日简报。会重算引擎输出（有写操作），因此同步正在写库时可能短暂拿不到锁。"""
    conn = _conn()
    try:
        d = (date or datetime.now().date().isoformat())[:10]
        try:
            brief = dailymod.build_daily_brief(conn, _cfg, d)
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower():
                raise
            return {"error": "E_DB_BUSY",
                    "message": "数据库正被同步任务写入，简报暂时算不出来。等同步结束后重试；"
                               "用 get_sync_status 能看到 elapsed_s 与 progress.stage。"}
        _audit(conn, "get_daily_brief", {"date": d}, "ok", "简报已生成")
        return brief
    finally:
        conn.close()

@mcp.tool()
def get_week_plan(week_start: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        d = date.fromisoformat((week_start or datetime.now().date().isoformat())[:10])
        ws = (d - timedelta(days=d.weekday())).isoformat()
        plan = conn.execute(
            "SELECT * FROM weekly_plans WHERE week_start=? AND status='active'", (ws,)).fetchone()
        if not plan:
            plan = conn.execute(
                "SELECT * FROM weekly_plans WHERE week_start=? AND status='draft'", (ws,)).fetchone()
        if not plan:
            return {"week_start": ws, "plan": None, "template_id": None,
                    "validation_warnings": [], "message": "本周暂无计划"}
        plan_json = json.loads(plan["plan"]) if isinstance(plan["plan"], str) else plan["plan"]
        return {
            "week_start": ws, "template_id": plan["template_id"], "plan": plan_json,
            "validation_warnings": json.loads(plan["validation_warnings"]) if plan["validation_warnings"] else [],
            "status": plan["status"],
        }
    finally:
        conn.close()

@mcp.tool()
def get_plan_vs_actual(week_start: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        d = date.fromisoformat((week_start or datetime.now().date().isoformat())[:10])
        ws = (d - timedelta(days=d.weekday())).isoformat()
        plan = conn.execute(
            "SELECT * FROM weekly_plans WHERE week_start=? AND status='active'", (ws,)).fetchone()
        if not plan:
            return {"week_start": ws, "completion_pct": None, "message": "本周无 active 计划"}
        plan_json = json.loads(plan["plan"]) if isinstance(plan["plan"], str) else plan["plan"]
        days = plan_json.get("days", plan_json)
        rows = []
        planned_total = 0.0
        actual_total = 0.0
        for day in sorted(days.keys()):
            dd = date.fromisoformat(ws) + timedelta(days=list(days.keys()).index(day)) if False else _day_to_date(ws, day)
            planned = sum(s.get("planned_au", 0) for s in days[day].get("sessions", []))
            act = conn.execute(
                "SELECT COALESCE(SUM(load_final),0) s FROM activities "
                "WHERE source=? AND substr(start_time,1,10)=?", (_src(), dd)).fetchone()["s"]
            act += conn.execute(
                "SELECT COALESCE(SUM(srpe_au),0) s FROM strength_sessions WHERE date=?", (dd,)).fetchone()["s"]
            planned_total += planned
            actual_total += (act or 0)
            rows.append({"day": day, "date": dd, "planned_au": planned, "actual_au": round(act or 0, 1)})
        return {"week_start": ws, "template_id": plan["template_id"], "slots": rows,
                "planned_au": round(planned_total, 1), "actual_au": round(actual_total, 1),
                "completion_pct": round(actual_total / planned_total, 3) if planned_total else None}
    finally:
        conn.close()

def _day_to_date(week_start: str, day: str) -> str:
    order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    ws = date.fromisoformat(week_start)
    return (ws + timedelta(days=order.index(day))).isoformat()

@mcp.tool()
def get_sync_status() -> dict:
    conn = _conn()
    try:
        last_sync = conn.execute("SELECT value FROM meta WHERE key='last_sync_at'").fetchone()
        # 固定用当天，并把日期一并返回：与 get_daily_brief 同源同参，
        # 避免两边口径不一致（曾经出现过 streak/last_input 两边不同的情况）。
        # 只读统计，不调 build_daily_brief：后者会写 engine_daily，同步进行中会撞
        # database is locked，把一个"查状态"的接口变成报错源。
        day = datetime.now().date().isoformat()
        logging = dailymod.logging_stats(conn, _cfg, day)
        from core import store_ext
        # sqlite3.Row 不能直接序列化（会变成 "<sqlite3.Row object at 0x...>"）
        obs = conn.execute("SELECT value FROM meta WHERE key='obs_state'").fetchone()
        _reconcile_sync_jobs(conn)
        jobs = _recent_sync_jobs(5)
        active = [j for j in jobs if j.get("status") in ("running", "queued")]
        stat = _sync_history_stats()
        # 明确告诉调用方「现在能不能拿同步说事」，避免它看到 running 就断定失败。
        if active:
            verdict = "syncing"
            advice = ("有同步任务在进行中，属正常状态：请按 elapsed_s 与 progress.stage 判断进展，"
                      "不要因为 status=running 就认为卡死或登录失效。")
            if stat:
                advice += (f"单次同步历史中位 {stat['median_s']:.0f} 秒、"
                           f"最慢 {stat['max_s']:.0f} 秒。")
        elif last_sync:
            verdict = "idle"
            advice = "当前无同步任务在进行。"
        else:
            verdict = "never"
            advice = "还没有成功同步过。"
        return {
            "last_sync_at": last_sync["value"] if last_sync else None,
            "sync_verdict": verdict,
            "sync_advice": advice,
            "expected_sync_seconds": stat or None,
            "logging": logging,
            "obs_state": obs["value"] if obs else None,
            "activity_count": conn.execute(
                "SELECT COUNT(*) c FROM activities WHERE source=?", (_src(),)).fetchone()["c"],
            "strength_count": conn.execute("SELECT COUNT(*) c FROM strength_sessions").fetchone()["c"],
            "coverage": store_ext.stats(conn, _src()),
            "sync_jobs": jobs,
        }
    finally:
        conn.close()

# ── 异步同步 job：长任务不再阻塞 MCP 调用 ─────────────────────
_SYNC_JOBS: dict = {}
_SYNC_LOCK = threading.Lock()
_SYNC_KEEP = 20
# 同一时刻只允许一个真实同步在跑：并发同步会抢同一个插件会话/写同一批表，
# 既容易互相覆盖，也会让日志互相串味。后来的任务排队等锁，状态仍显示 running。
_SYNC_RUN_LOCK = threading.Lock()
# 进程被杀（重启/崩溃）时后台线程会一起消失，sync_jobs 里就留下永久的
# "running" 僵尸行。启动时把「内存里没有 + 已启动超过阈值」的 running 收成
# interrupted，避免状态面板永远显示「同步卡住」。
# 心跳超过这个时长没有更新，才认为任务已死。正常同步每几秒就会刷一次心跳，
# 因此这里可以设得比较短（2 分钟），不必再容忍半小时的假「正在同步」。
_STALE_JOB_MINUTES = 2


def _reconcile_sync_jobs(conn=None) -> int:
    """回收僵尸同步任务：内存里没有、且心跳超过阈值的 running 行记为 interrupted。"""
    owned = set()
    with _SYNC_LOCK:
        owned = {k for k, v in _SYNC_JOBS.items() if v.get("status") == "running"}
    cutoff = (datetime.now() - timedelta(minutes=_STALE_JOB_MINUTES)).isoformat(timespec="seconds")
    # 优先用心跳；老数据没有 heartbeat_at 时退回 started_at
    sql = ("SELECT job_id, started_at FROM sync_jobs WHERE status='running' "
           "AND COALESCE(heartbeat_at, started_at, '') < ?")
    own_conn = conn is None
    try:
        c = _conn() if own_conn else conn
    except Exception:  # noqa: BLE001
        return 0
    try:
        rows = [r for r in c.execute(sql, (cutoff,)) if r["job_id"] not in owned]
        if not rows:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        for r in rows:
            c.execute(
                "UPDATE sync_jobs SET status='interrupted', finished_at=?, "
                "error=? WHERE job_id=? AND status='running'",
                (now, "进程在同步过程中退出，任务中断（启动时自动回收）", r["job_id"]))
        c.commit()
        return len(rows)
    except Exception:  # noqa: BLE001
        try:
            c.rollback()
        except Exception:  # noqa: BLE001
            pass
        return 0
    finally:
        if own_conn:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass


try:  # 模块导入即执行一次：MCP 进程启动后状态面板立刻干净
    _reconcile_sync_jobs()
except Exception:  # noqa: BLE001
    pass


def _sync_job_persist(conn, j: dict) -> None:
    """把同步任务状态写进 sync_jobs 表，进程重启后仍可回溯。"""
    try:
        res = j.get("result")
        hb = j.get("heartbeat_at") or datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "INSERT INTO sync_jobs(job_id, status, started_at, finished_at, elapsed_s, "
            "days, download_fit, full, error, result, heartbeat_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET status=excluded.status, "
            "finished_at=excluded.finished_at, elapsed_s=excluded.elapsed_s, "
            "error=excluded.error, result=excluded.result, "
            "heartbeat_at=excluded.heartbeat_at",
            (j["job_id"], j.get("status"), j.get("started_at"), j.get("finished_at"),
             j.get("elapsed_s"), j.get("days"), int(bool(j.get("download_fit"))),
             int(bool(j.get("full"))), j.get("error"),
             json.dumps(res, ensure_ascii=False) if res else None, hb))
    except Exception:  # noqa: BLE001
        pass


def _sync_job_write(j: dict) -> None:
    try:
        conn = _conn()
        try:
            _sync_job_persist(conn, j)
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass


def _sync_history_stats() -> dict:
    """历史同步耗时统计，给调用方一个「多久算正常」的参照。"""
    try:
        conn = _conn()
        try:
            vals = [r[0] for r in conn.execute(
                "SELECT elapsed_s FROM sync_jobs WHERE elapsed_s IS NOT NULL "
                "AND status='done' ORDER BY started_at DESC LIMIT 20") if r[0]]
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        vals = []
    if not vals:
        return {}
    vals.sort()
    return {"samples": len(vals), "median_s": round(vals[len(vals) // 2], 1),
            "max_s": round(vals[-1], 1)}


def _sync_job_summary(j: dict) -> dict:
    """只保留关键字段，result 里的 coverage 太大，挑有用的部分返回。

    running 的任务必须给出「已经跑了多久」和「跑到哪一步」，否则调用方看到
    status=running 却没有任何时间信息，只能瞎猜是正常还是卡死——实测因此
    误判过「同步卡住、插件登录失效」（实际 3 分钟就正常完成了）。
    """
    item = {k: j.get(k) for k in
            ("job_id", "status", "started_at", "finished_at", "days",
             "download_fit", "full", "error", "elapsed_s")}
    st = j.get("started_at")
    if j.get("status") in ("running", "queued") and st:
        try:
            begin = datetime.fromisoformat(st)
            item["elapsed_s"] = round((datetime.now() - begin).total_seconds(), 1)
        except (TypeError, ValueError):
            pass
    if j.get("progress"):
        item["progress"] = j["progress"]
    if j.get("queued_behind"):
        item["queued_behind"] = j["queued_behind"]
    res = j.get("result")
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except (TypeError, ValueError):
            res = None
    if res:
        item["result"] = {k: res.get(k) for k in (
            "mode", "activities", "inserted", "splits", "fit_files",
            "days", "raw_written", "full_error") if k in res}
        cov = res.get("coverage") or {}
        if cov:
            item["result"]["coverage"] = {
                k: cov.get(k) for k in ("activities_with_splits", "activity_split_detail")
                if k in cov}
    return item


def _recent_sync_jobs(n: int = 5) -> list:
    """优先读内存（当前进程的活跃任务），再并入数据库历史，去重后按时间倒序。"""
    merged: dict = {}
    with _SYNC_LOCK:
        for j in _SYNC_JOBS.values():
            merged[j["job_id"]] = dict(j)
    try:
        conn = _conn()
        try:
            for r in conn.execute(
                    "SELECT * FROM sync_jobs ORDER BY started_at DESC LIMIT ?", (n * 3,)):
                d = dict(r)
                if d["job_id"] not in merged:
                    merged[d["job_id"]] = d
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass
    ordered = sorted(merged.values(),
                     key=lambda j: j.get("started_at") or "", reverse=True)
    return [_sync_job_summary(j) for j in ordered[:n]]


def _sync_job(job_id: str) -> Optional[dict]:
    with _SYNC_LOCK:
        j = _SYNC_JOBS.get(job_id)
        if j:
            return dict(j)
    try:
        conn = _conn()
        try:
            r = conn.execute("SELECT * FROM sync_jobs WHERE job_id=?", (job_id,)).fetchone()
            return dict(r) if r else None
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        return None


def _finalize_sync(box: dict, days: int) -> dict:
    """同步收尾：写 last_sync_at、取覆盖度、附带回退错误。"""
    result = dict(box.get("result") or {})
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO meta(key,value) VALUES('last_sync_at',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (datetime.now().isoformat(timespec="seconds"),))
        conn.commit()
        from core import store_ext
        coverage = store_ext.stats(conn, _src())
    finally:
        conn.close()
    if box.get("full_error"):
        result["full_error"] = box["full_error"]
    result["requested_days"] = days
    result["coverage"] = coverage
    return result


def _start_sync_job(days: int, download_fit: bool, full: bool) -> dict:
    started = datetime.now()
    # 已经有同参数任务在跑/排队时直接复用，避免重复触发（曾出现同参数开两个任务，
    # 两个都显示 running，看起来像「都卡住了」）。
    with _SYNC_LOCK:
        for k, v in _SYNC_JOBS.items():
            if (v.get("status") in ("running", "queued")
                    and v.get("days") == days
                    and bool(v.get("download_fit")) == bool(download_fit)
                    and bool(v.get("full")) == bool(full)):
                return {"reused": True, **_sync_job_summary(dict(v)),
                        "hint": "已有相同参数的同步任务在进行中，已复用该任务，不要重复启动。"}
        busy = [v for v in _SYNC_JOBS.values() if v.get("status") == "running"]
    jid = f"sync-{started.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    with _SYNC_LOCK:
        if len(_SYNC_JOBS) > _SYNC_KEEP:
            for k in sorted(_SYNC_JOBS, key=lambda k: _SYNC_JOBS[k].get("started_at") or "")[:-_SYNC_KEEP]:
                _SYNC_JOBS.pop(k, None)
        _SYNC_JOBS[jid] = {"job_id": jid,
                           "status": "queued" if busy else "running",
                           "days": days,
                           "download_fit": bool(download_fit), "full": bool(full),
                           "started_at": started.isoformat(timespec="seconds")}
        if busy:
            _SYNC_JOBS[jid]["queued_behind"] = busy[0].get("job_id")
    try:
        conn = _conn()
        try:
            _sync_job_persist(conn, _SYNC_JOBS[jid])
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass

    hb_state = {"last_write": 0.0}

    def _on_progress(stage: str, info: dict) -> None:
        import time as _time
        now_iso = datetime.now().isoformat(timespec="seconds")
        with _SYNC_LOCK:
            j = _SYNC_JOBS.get(jid)
            if not j:
                return
            j["progress"] = {"stage": stage, "at": now_iso, **(info or {})}
            j["heartbeat_at"] = now_iso
            snap = dict(j)
        # 心跳落库节流到 5 秒一次，避免密集 INSERT 拖慢同步
        if _time.time() - hb_state["last_write"] >= 5:
            hb_state["last_write"] = _time.time()
            _sync_job_write(snap)

    def _worker():
        try:
            with _SYNC_RUN_LOCK:  # 串行执行，避免两个同步抢同一个插件会话
                # 拿到锁才真正开跑；之前可能一直在排队
                with _SYNC_LOCK:
                    j = _SYNC_JOBS.get(jid)
                    if j:
                        j["status"] = "running"
                        j.pop("queued_behind", None)
                        j["started_at"] = datetime.now().isoformat(timespec="seconds")
                box = _run_sync_blocking(days, download_fit, full=full, timeout=7200,
                                         progress_cb=_on_progress)
            res = _finalize_sync(box, days)
            with _SYNC_LOCK:
                _SYNC_JOBS[jid].update(
                    status="done", result=res,
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    elapsed_s=round((datetime.now() - started).total_seconds(), 1))
                snap = dict(_SYNC_JOBS[jid])
            _sync_job_write(snap)
        except BaseException as e:  # noqa: BLE001
            with _SYNC_LOCK:
                _SYNC_JOBS[jid].update(
                    status="failed", error=f"{type(e).__name__}: {e}",
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    elapsed_s=round((datetime.now() - started).total_seconds(), 1))
                snap = dict(_SYNC_JOBS[jid])
            _sync_job_write(snap)

    threading.Thread(target=_worker, daemon=True, name=jid).start()
    stat = _sync_history_stats()
    hint = ("同步已在后台启动，不会阻塞对话。用 get_sync_status() 轮询同名 job_id；"
            "status 为 running/queued 都属正常，看 elapsed_s 与 progress.stage 判断进展。")
    if stat:
        hint += (f" 单次同步历史中位 {stat['median_s']:.0f} 秒、最慢 {stat['max_s']:.0f} 秒，"
                 "超过这个量级再考虑是否异常。")
    return {"job_id": jid,
            "status": "queued" if _SYNC_JOBS.get(jid, {}).get("status") == "queued" else "running",
            "days": days,
            "started_at": started.isoformat(timespec="seconds"),
            "expected_seconds": stat or None,
            "hint": hint}


def _run_sync_blocking(days: int, download_fit: bool, full: bool = True,
                       timeout: int = 1800, progress_cb=None):
    """在独立线程中执行同步：MCP 工具运行在事件循环内，不能直接 asyncio.run。

    full=True 走 ingest.plugin_full（插件全部只读工具 + 原始存档）；
    full=False 或全量失败时回退到 ingest.plugin_bridge（旧的最小采集路径）。
    """
    import threading

    from core.config import get as cfg_get
    from ingest import plugin_full

    full = bool(full) and bool(cfg_get(_cfg, "garmin_plugin.full_sync", True))
    end = date.today()
    start = end - timedelta(days=max(1, days) - 1)
    box: dict = {}

    def _full():
        return plugin_full.run(
            start.isoformat(), end.isoformat(), 1, download_fit,
            plugin_full.DEFAULTS["node"], plugin_full.DEFAULTS["mcp_js"],
            plugin_full.DEFAULTS["session"], plugin_full.DEFAULTS["username"],
            plugin_full.DEFAULTS["region"], plugin_full.DEFAULTS["account"],
            plugin_full.DEFAULTS["fit_dir"], progress_cb=progress_cb)

    def _legacy():
        from ingest import plugin_bridge
        daily, acts, inserted = plugin_bridge.run(
            start.isoformat(), end.isoformat(), 100, download_fit, True,
            plugin_bridge.DEFAULTS["node"], plugin_bridge.DEFAULTS["mcp_js"],
            plugin_bridge.DEFAULTS["session"], plugin_bridge.DEFAULTS["username"],
            plugin_bridge.DEFAULTS["region"], plugin_bridge.DEFAULTS["account"],
            plugin_bridge.DEFAULTS["fit_dir"])
        return {"mode": "legacy", "daily_days": len(daily), "activities_listed": len(acts),
                "activities_inserted": inserted}

    def _worker():
        try:
            if full:
                try:
                    box["result"] = _full()
                    box["result"]["mode"] = "full"
                    return
                except BaseException as e:  # noqa: BLE001
                    box["full_error"] = f"{type(e).__name__}: {e}"
            box["result"] = _legacy()
        except BaseException as e:  # noqa: BLE001
            box["error"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join(timeout=timeout)
    if th.is_alive():
        raise TimeoutError(f"Garmin 同步超过 {timeout} 秒未完成")
    if "error" in box:
        raise RuntimeError(box["error"])
    return box


@mcp.tool()
def sync_garmin(days: int = 30, download_fit: bool = False, full: bool = True,
                wait: bool = False) -> dict:
    """从 Garmin 插件拉取最近 N 天的数据并写入本地数据库。

    **默认异步**（wait=False）：立即返回 job_id，后台线程执行，不阻塞对话；
    用 get_sync_status() 轮询 job_status（status=done 时看 result）。
    需要一次性结果时传 wait=True（会最长阻塞到超时，慎用）。

    full=True（默认）调用插件的**全部只读工具**：活动（完整详情）、睡眠、心率、步数、体重、
    HRV 摘要与夜间读数、压力/身体电量时序、训练准备度、训练状态、负荷平衡、VO2max、
    比赛预测、训练库、个人资料；原始返回 gzip 存档到 archive/plugin_raw；另用本地 FIT 回填
    运动分段（lap/1km）。睡眠阶段时间线来自 SDK 直读（插件 get_garmin_sleep 不含）。
    full=False 走旧的 plugin_bridge 最小路径。

    download_fit=True 会为当期活动下载缺失的 FIT（分段回填需要它）。
    """
    if not wait:
        return _start_sync_job(days, download_fit, full)
    box = _run_sync_blocking(days, download_fit, full=full)
    return _finalize_sync(box, days)


@mcp.tool()
def get_sleep_detail(date: Optional[str] = None) -> dict:
    """某一天的睡眠明细：入睡/醒来时刻、各阶段时间线、睡眠评分与评分分项、夜间心率/压力/
    身体电量/HRV/呼吸的时间序列（可用时）。"""
    conn = _conn()
    try:
        d = (date or datetime.now().date().isoformat())[:10]
        dm = conn.execute("SELECT * FROM daily_metrics WHERE source=? AND date=?",
                          (_src(), d)).fetchone()
        stages = [dict(r) for r in conn.execute(
            "SELECT seq, stage, start_local, end_local, seconds FROM sleep_stages "
            "WHERE source=? AND date=? ORDER BY seq", (_src(), d)).fetchall()]
        metrics = {r["metric"]: r["value"] for r in conn.execute(
            "SELECT metric, value FROM garmin_metrics WHERE source=? AND date=? AND ("
            "metric LIKE 'sleep%' OR metric LIKE 'avg_sleep%' OR metric LIKE 'avg_overnight%' "
            "OR metric LIKE 'respiration%' OR metric LIKE 'body_battery_change' "
            "OR metric LIKE 'restless%' OR metric LIKE 'awake_count' OR metric LIKE 'hrv_%')",
            (_src(), d)).fetchall()}
        series = {}
        for r in conn.execute(
                "SELECT kind, ts_local, value FROM sleep_series WHERE date=? ORDER BY kind, ts_local",
                (d,)).fetchall():
            series.setdefault(r["kind"], []).append([r["ts_local"], r["value"]])
        return {
            "date": d,
            "sleep": None if not dm else {
                "sleep_hours": dm["sleep_hours"], "deep_h": dm["sleep_deep_h"],
                "light_h": dm["sleep_light_h"], "rem_h": dm["sleep_rem_h"],
                "awake_h": dm["sleep_awake_h"], "start": dm["sleep_start"],
                "end": dm["sleep_end"], "hrv_last_night": dm["hrv_last_night"],
                "resting_hr": dm["resting_hr"],
            },
            "stage_timeline": stages,
            "metrics": metrics,
            "series_points": {k: len(v) for k, v in series.items()},
            "series": series,
        }
    finally:
        conn.close()


@mcp.tool()
def get_activities(date_range: int = 14, sport_id: Optional[str] = None) -> list:
    conn = _conn()
    try:
        start = (datetime.now().date() - timedelta(days=date_range)).isoformat()
        if sport_id:
            rows = conn.execute(
                "SELECT id, substr(start_time,1,10) AS date, sport_id, duration_min, distance_km, "
                "avg_hr, max_hr, avg_pace_min_km, rpe, srpe_au, hr_trimp, load_final, "
                "load_path_used, intensity_domain, mismatch_flag, annotation "
                "FROM activities WHERE source=? AND start_time>=? AND sport_id=? "
                "ORDER BY start_time", (_src(), start, sport_id)).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, substr(start_time,1,10) AS date, sport_id, duration_min, distance_km, "
                "avg_hr, max_hr, avg_pace_min_km, rpe, srpe_au, hr_trimp, load_final, "
                "load_path_used, intensity_domain, mismatch_flag, annotation "
                "FROM activities WHERE source=? AND start_time>=? ORDER BY start_time",
                (_src(), start)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

# ── 分段读取：get_activity_detail ─────────────────────────────

def _fmt_pace(pace_min_km) -> Optional[str]:
    """配速（min/km）→ 'm:ss'；0 或空返回 None。"""
    if not pace_min_km or pace_min_km <= 0:
        return None
    sec = int(round(float(pace_min_km) * 60))
    return f"{sec // 60}:{sec % 60:02d}"


def _resolve_activity(conn, activity_id):
    """activity_id 可为本地整数 id、Garmin activityId，或 'plugin:<id>' 形式。"""
    key = str(activity_id).strip()
    try:
        row = conn.execute("SELECT * FROM activities WHERE id=?", (int(key),)).fetchone()
        if row:
            return row
    except (TypeError, ValueError):
        pass
    clean = key.split("@")[0].replace("plugin:", "").strip()
    for cand in (key, clean, f"plugin:{clean}"):
        row = conn.execute(
            "SELECT * FROM activities WHERE garmin_activity_id=? ORDER BY id DESC LIMIT 1",
            (cand,)).fetchone()
        if row:
            return row
    # COROS 的 labelId 存在 external_id；按它也能定位（source 无关）
    for cand in (key, clean):
        row = conn.execute(
            "SELECT * FROM activities WHERE external_id=? ORDER BY id DESC LIMIT 1",
            (cand,)).fetchone()
        if row:
            return row
    return None


def _backfill_one(conn, row) -> int:
    """库里没有分段时，就地用本地 FIT 补一份（不联网）。返回写入条数。"""
    from pathlib import Path as _P
    cfg = _cfg
    candidates = []
    if row["fit_path"]:
        candidates.append(_P(row["fit_path"]))
    gid = (row["garmin_activity_id"] or "").replace("plugin:", "").strip()
    if gid.isdigit():
        fit_root = _P(cfg["garmin_plugin"].get("fit_dir") or "data/garmin_fit")
        if not fit_root.is_absolute():
            fit_root = _P(cfg["_root"]) / fit_root
        if fit_root.exists():
            candidates.extend(fit_root.rglob(f"{gid}.fit"))
    files = [f for f in candidates if f and f.exists()]
    if not files:
        return 0
    try:
        from ingest import fit_parser
        return fit_parser.rebuild_splits(cfg, files, conn=conn)
    except Exception:  # noqa: BLE001
        return 0


@mcp.tool()
def get_activity_detail(activity_id: str, granularity: str = "auto",
                        backfill: bool = True) -> dict:
    """单次活动的完整明细，重点是**分段数据**（每段距离/用时/配速/均心率/最高心率/爬升）。

    activity_id：本地活动 id（如 "685"）、Garmin activityId（如 "658766818"），
    或 get_activities 返回的 garmin_activity_id 形式（"plugin:658766818"）。

    granularity：
      - "km"   → 每公里分段（做后程掉速、配速稳定性分析用这个）
      - "lap"  → 设备圈分段（手动/自动圈，含每圈起止时刻）
      - "auto" → 有圈分段就返回圈，否则返回公里分段（默认）

    backfill=True 时，如果库里还没有分段，会尝试用本地 FIT 文件即时补写。
    返回 summary（总距离/总时长/均配速/均心率）+ splits（分段列表）+
    split_summary（前/后半程配速对比、最快最慢公里、掉速率）；无数据时给出说明。
    """
    conn = _conn()
    try:
        row = _resolve_activity(conn, activity_id)
        if not row:
            return {"error": "E_NOT_FOUND",
                    "message": f"找不到活动 {activity_id}，先用 get_activities 查 id"}
        aid = row["id"]
        g = (granularity or "auto").lower()

        def _load(types):
            marks = ",".join("?" * len(types))
            detail = [dict(r) for r in conn.execute(
                "SELECT seq, distance_m, duration_s, pace_min_km, avg_hr, max_hr, "
                "elevation_gain_m, elevation_loss_m, net_elevation_m, avg_grade_pct, "
                "max_grade_pct, gap_pace_min_km, split_type, start_time, end_time, source "
                "FROM activity_split_detail WHERE activity_id=? AND split_type IN (" + marks + ") "
                "ORDER BY seq", (aid, *types)).fetchall()]
            if detail:
                return detail
            # 兼容：只有旧表数据时
            return [dict(r) for r in conn.execute(
                "SELECT km AS seq, distance_m, duration_s, pace_min_km, avg_hr, max_hr, "
                "elevation_gain_m, split_type, start_time, end_time, source "
                "FROM activity_splits WHERE activity_id=? AND split_type IN (" + marks + ") "
                "ORDER BY km", (aid, *types)).fetchall()]

        if g == "lap":
            rows = _load(("lap",))
        elif g == "km":
            rows = _load(("km", "auto"))
        else:
            rows = _load(("lap",)) or _load(("km", "auto"))

        filled = 0
        if not rows and backfill:
            filled = _backfill_one(conn, row)
            if filled:
                rows = (_load(("lap",)) if g == "lap"
                        else _load(("km", "auto")) or _load(("lap",)))

        for r in rows:
            r["pace"] = _fmt_pace(r.get("pace_min_km"))
            if r.get("gap_pace_min_km"):
                r["gap_pace"] = _fmt_pace(r["gap_pace_min_km"])
                if r.get("pace_min_km"):
                    r["gap_vs_actual_sec"] = round(
                        (r["pace_min_km"] - r["gap_pace_min_km"]) * 60, 1)
        km_rows = [r for r in rows if r.get("split_type") in ("km", "auto")]

        summary = {
            "id": aid,
            "garmin_activity_id": row["garmin_activity_id"],
            "start_time": row["start_time"],
            "sport_id": row["sport_id"],
            "distance_km": row["distance_km"],
            "duration_min": row["duration_min"],
            "avg_pace": _fmt_pace(row["avg_pace_min_km"]),
            "avg_hr": row["avg_hr"],
            "max_hr": row["max_hr"],
            "elevation_gain_m": row["elevation_gain_m"],
        }
        if km_rows:
            g_sum = sum(r.get("elevation_gain_m") or 0 for r in km_rows)
            l_sum = sum(r.get("elevation_loss_m") or 0 for r in km_rows)
            d_sum = sum(r.get("distance_m") or 0 for r in km_rows)
            gap_num = sum((r.get("gap_pace_min_km") or 0) * (r.get("distance_m") or 0)
                          for r in km_rows)
            summary["elevation_gain_split_m"] = round(g_sum, 1)
            summary["elevation_loss_split_m"] = round(l_sum, 1)
            if d_sum:
                summary["climb_density_m_per_km"] = round(g_sum / (d_sum / 1000), 1)
            if d_sum and gap_num:
                summary["gap_pace"] = _fmt_pace(gap_num / d_sum)

        out = {"summary": summary, "granularity": g, "split_count": len(rows), "splits": rows}
        if filled:
            out["backfilled_splits"] = filled

        if not rows:
            out["message"] = (
                "该活动还没有分段数据。可用 sync_garmin(download_fit=true) 下载 FIT 后重试，"
                "或确认 data/garmin_fit 下存在 <garminActivityId>.fit。")
            return out

        if km_rows:
            paces = [(r["seq"], r["pace_min_km"]) for r in km_rows if r.get("pace_min_km")]
            if paces:
                half = len(paces) // 2
                first = sum(p for _, p in paces[:half]) / max(1, half)
                second = sum(p for _, p in paces[half:]) / max(1, len(paces) - half)
                fastest = min(paces, key=lambda x: x[1])
                slowest = max(paces, key=lambda x: x[1])
                out["split_summary"] = {
                    "first_half_avg_pace": _fmt_pace(first),
                    "second_half_avg_pace": _fmt_pace(second),
                    "second_half_drift_sec_per_km": round((second - first) * 60, 1),
                    "fastest_km": fastest[0], "fastest_pace": _fmt_pace(fastest[1]),
                    "slowest_km": slowest[0], "slowest_pace": _fmt_pace(slowest[1]),
                    "pace_range_sec_per_km": round((slowest[1] - fastest[1]) * 60, 1),
                }
        _audit(conn, "get_activity_detail",
               {"activity_id": activity_id, "granularity": g}, "ok", f"{len(rows)} 段")
        return out
    finally:
        conn.close()

@mcp.tool()
def get_grade_analysis(activity_id: Optional[str] = None, range_days: int = 90,
                       min_distance_km: float = 3.0) -> dict:
    """坡度-配速分析：分段地形构成、上坡惩罚/下坡收益、坡度调整配速（GAP）。

    **重要方法论**：整次活动的爬升密度不能用来判断分段坡度影响。同样的平均值
    既可以来自缓坡连绵，也可以来自陡上陡下交替——实测你的数据里，活动平均的
    实际-GAP 差只有 0.2–2 秒，但单个分段的修正量可达 47–55 秒（相差近百倍）。
    要看分段级差异，必须用 terrain_breakdown / segment_deviation /
    max_segment_gap_delta_sec。

    用法一：给 activity_id → 单次活动
      - splits：每段带 terrain 标签（climb/descent/mixed/rolling/flat）、
        段内起伏 roughness_m、平均/最大坡度、实际配速、GAP
      - terrain_breakdown：按地形分组统计（段数/距离/爬升/实际配速/GAP）
      - segment_deviation：用 GAP 归一化找「相对最费力 / 最轻松」的段
        （GAP 已扣掉坡度，所以这里的偏离是真实用力或疲劳，不是地形）
      - asymmetry：上坡惩罚 vs 下坡收益（单次样本常不足，会明确标注）
      - summary.max_segment_gap_delta_sec：本次分段级坡度修正的最大值

    用法二：不给 activity_id → 跨活动统计
      - overall：全周期池化回归的上坡惩罚/下坡收益（样本量大才可信）
      - period_compare：近 N 周 vs 之前 N 周的对比（含可信度标注）
      - weeks：按周的分段级地形构成（含每周最大段内 GAP 修正）

    关键概念：
      - GAP = 实际配速 ÷ 坡度代价比（Minetti 2002）。上坡段 GAP 比实际配速**快**，
        下坡段更慢。判断「这段是否掉速」要看 GAP 不看实际配速。
      - uphill_penalty_sec_per_1pct：每 +1% 坡度慢多少秒/km（典型 10–20）。
      - asymmetry_ratio = 下坡收益/上坡惩罚（典型 0.4–0.8，下坡收不回上坡损失）。
      - 合并成一条直线的 r2 天然很低（0.01 级），因为上下坡效应互相抵消——
        这不代表坡度没影响，要看分开的斜率。
    """
    from core import grade as grademod
    conn = _conn()
    try:
        if activity_id is not None:
            row = _resolve_activity(conn, activity_id)
            if not row:
                return {"error": "E_NOT_FOUND",
                        "message": f"找不到活动 {activity_id}，先用 get_activities 查 id"}
            _backfill_one(conn, row)
            rep = grademod.analyze_activity(conn, row["id"])
            if not rep.get("splits"):
                return {"error": "E_NO_SPLITS", "message": rep.get("message", "无分段数据"),
                        "activity": row["garmin_activity_id"]}
            for sp in rep["splits"]:
                sp["pace"] = _fmt_pace(sp.get("pace_min_km"))
                sp["gap_pace"] = _fmt_pace(sp.get("gap_pace_min_km"))
            rep["activity"] = {"id": row["id"], "start_time": row["start_time"],
                               "sport_id": row["sport_id"],
                               "distance_km": row["distance_km"]}
            _audit(conn, "get_grade_analysis", {"activity_id": activity_id}, "ok",
                   f"{len(rep['splits'])} 段")
            return rep

        # ── 跨活动统计 ──
        return {
            "range_days": range_days,
            "overall": grademod.pooled_grade_response(conn, range_days=max(range_days, 365)),
            "period_compare": grademod.period_compare(conn, recent_weeks=8),
            "weeks": grademod.weekly_terrain(conn, range_days=range_days),
            "scope_note": (
                "overall 用全周期（≥365 天）池化，样本量足够，斜率可信；"
                "period_compare 每侧需 ≥40 个上坡段才给结论，否则标 insufficient；"
                "weeks 只给分段级地形构成与爬升量，不给每周斜率——"
                "单周上坡段只有 5–15 个，斜率会在 −8~+51 间乱跳，是噪声不是趋势。"),
        }
    finally:
        conn.close()


@mcp.tool()
def get_strength_history(exercise_id: Optional[str] = None, range: int = 30) -> list:
    conn = _conn()
    try:
        start = (datetime.now().date() - timedelta(days=range)).isoformat()
        if exercise_id:
            rows = conn.execute(
                "SELECT * FROM strength_sessions WHERE date>=? AND exercise_id=? ORDER BY date",
                (start, exercise_id)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM strength_sessions WHERE date>=? ORDER BY date", (start,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

@mcp.tool()
def get_cycle_status() -> dict:
    conn = _conn()
    try:
        periods = [dict(r) for r in conn.execute(
            "SELECT start_date, end_date FROM cycle_periods ORDER BY start_date").fetchall()]
        pred = cyclemod.predict(datetime.now().date(), periods)
        flags = cyclemod.evaluate_flags(periods, datetime.now().date(), _cfg)
        return {"prediction": pred, "flags": flags}
    finally:
        conn.close()

@mcp.tool()
def get_audit_log(range: int = 30, tool_name: Optional[str] = None) -> list:
    conn = _conn()
    try:
        start = (datetime.now() - timedelta(days=range)).isoformat(timespec="seconds")
        if tool_name:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE ts>=? AND tool_name=? ORDER BY ts DESC LIMIT 500",
                (start, tool_name)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE ts>=? ORDER BY ts DESC LIMIT 500", (start,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

@mcp.tool()
def get_learning_status() -> dict:
    conn = _conn()
    try:
        return {"entries": learning.learning_status(conn),
                "note": "教练会呈现证据并请你裁决；你不代决，引擎不悄悄乱调。"}
    finally:
        conn.close()

def _normalize_sleep_feel(v):
    """sleep_feel 入参统一成库里约定的 1–5 制。

    用户直觉常报「8/10」，早期靠人工按规则 A 折算（6–10 → 3–5），既易错又没留痕。
    现在直接接受 1–10：>5 视为 10 分制，按 round(v/2) 折算并夹到 1–5。
    返回 (落库值, 是否折算, 原始值)。
    """
    if v is None:
        return None, False, None
    try:
        n = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"sleep_feel 必须是数字，收到 {v!r}") from None
    if 1 <= n <= 5:
        return int(round(n)), False, n
    if 1 <= n <= 10:
        return max(1, min(5, int(round(n / 2)))), True, n
    raise ValueError(f"sleep_feel 必须在 1–10 之间，收到 {v!r}")


@mcp.tool()
def log_subjective(date: str, soreness: int, sleep_feel: int, injury_flag: bool,
                   note: Optional[str] = None, confirm: bool = False,
                   confirm_code: Optional[str] = None) -> dict:
    """记录当日主观状态。

    soreness：0–10（与用户直觉一致）。
    sleep_feel：**接受 1–10 或 1–5**。>5 视为 10 分制，自动折算到库里的 1–5 制
    （规则 A：round(v/2)，夹到 1–5），折算结果与原始值都会回显。
    """
    raw_sleep = sleep_feel
    try:
        sleep_feel, converted, raw_sleep = _normalize_sleep_feel(sleep_feel)
    except ValueError as e:
        return {"error": "E_PARAM", "message": str(e)}
    conn = _conn()
    try:
        params = {"date": date, "soreness": soreness, "sleep_feel": sleep_feel,
                  "sleep_feel_input": raw_sleep, "injury_flag": injury_flag, "note": note}
        needs_code = bool(injury_flag) or _upgrade_s2(conn)
        if not confirm:
            _, code = _store.open("log_subjective", params, needs_code)
            if needs_code:
                notifymod.notify(_cfg, f"确认码：{code}（录入主观）", kind="code")
            _audit(conn, "log_subjective", params, "E_CONFIRM_REQUIRED", "待确认")
            sleep_txt = f"睡眠感受 {sleep_feel}/5"
            if converted:
                sleep_txt += f"（你给的是 {raw_sleep:g}/10，已折算）"
            if needs_code:
                msg = "确认码已推送到您的设备，请念给我"
            else:
                msg = (f"待写：{date} 酸痛 {soreness}/10，{sleep_txt}，"
                       f"伤病旗 {injury_flag}。请用户确认后重调。")
            return {"error": "E_CONFIRM_REQUIRED", "message": msg}
        res = _store.consume("log_subjective", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_subjective", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        store.upsert_subjective(conn, date, soreness, sleep_feel, note, injury_flag)
        dailymod.compute_engine_daily(conn, _cfg, date)
        _audit(conn, "log_subjective", params, "ok", "已保存")
        out = {"ok": True, "date": date, "soreness": soreness, "sleep_feel": sleep_feel}
        if converted:
            out["sleep_feel_input"] = raw_sleep
            out["sleep_feel_note"] = (f"输入 {raw_sleep:g}/10 已折算为 {sleep_feel}/5（库里统一 1–5 制）")
        return out
    finally:
        conn.close()

@mcp.tool()
def log_strength(date: str, exercise_id: str, pattern: str, sets: int, reps: int,
                 rpe: int, duration_s: Optional[int] = None, weight_kg: Optional[float] = None,
                 added_kg: Optional[float] = None, note: Optional[str] = None,
                 confirm: bool = False, confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"date": date, "exercise_id": exercise_id, "pattern": pattern, "sets": sets,
                  "reps": reps, "rpe": rpe, "duration_s": duration_s, "weight_kg": weight_kg,
                  "added_kg": added_kg, "note": note}
        needs_code = _upgrade_s2(conn)
        if not confirm:
            _, code = _store.open("log_strength", params, needs_code)
            if needs_code:
                notifymod.notify(_cfg, f"确认码：{code}（力量）", kind="code")
            _audit(conn, "log_strength", params, "E_CONFIRM_REQUIRED", "待确认")
            msg = ("确认码已推送到您的设备，请念给我" if needs_code else
                   f"待写：{date} {exercise_id} {sets}×{reps} @RPE{rpe}。请用户确认后重调。")
            return {"error": "E_CONFIRM_REQUIRED", "message": msg}
        res = _store.consume("log_strength", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_strength", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        out = store.log_strength_row(conn, _cfg, date, exercise_id, pattern, sets, reps,
                                     duration_s, weight_kg, added_kg, rpe, note)
        _audit(conn, "log_strength", params, "ok", "已保存")
        return {"ok": True, **out}
    finally:
        conn.close()

@mcp.tool()
def log_activity_rpe(date: str, sport_id: str, rpe: int,
                     activity_id: Optional[str] = None, overwrite: bool = False,
                     confirm: bool = False,
                     confirm_code: Optional[str] = None) -> dict:
    """给某次活动录 RPE（1–10），并按 sRPE 重算当日训练负荷。

    **同一天同一运动类型常有多条活动**（早课/下午课/晚课），只有 date+sport_id 无法区分。
    因此：
      - 传 activity_id（get_activities 返回的 id）→ 精确定位；
      - 不传且当天同类活动不唯一 → 返回 E_AMBIGUOUS 并列出候选，不会随便挑一条写；
      - 目标活动已有 RPE → 返回 E_ALREADY_SET，需显式 overwrite=true 才覆盖。

    返回值包含被命中的 activity_id / start_time / distance_km，便于核对。
    """
    conn = _conn()
    try:
        params = {"date": date, "sport_id": sport_id, "rpe": rpe,
                  "activity_id": activity_id, "overwrite": overwrite}
        # 先校验目标活动再走确认流程：否则用户念完确认码才被告知"歧义/已存在"，
        # 白白多一轮交互。
        try:
            probe = store.resolve_rpe_target(conn, date, sport_id, activity_id, _cfg)
        except LookupError as e:
            msg = str(e)
            code = "E_AMBIGUOUS" if "无法确定写哪一条" in msg else "E_NOT_FOUND"
            _audit(conn, "log_activity_rpe", params, code, msg[:200])
            return {"error": code, "message": msg}
        if probe["rpe"] is not None and not overwrite:
            msg = (f"活动 id={probe['id']}（{probe['start_time'][:16]}，"
                   f"{probe['distance_km']} km）已有 RPE={probe['rpe']}。"
                   "如需覆盖请传 overwrite=true。")
            _audit(conn, "log_activity_rpe", params, "E_ALREADY_SET", msg[:200])
            return {"error": "E_ALREADY_SET", "message": msg}
        needs_code = _upgrade_s2(conn)
        if not confirm:
            _, code = _store.open("log_activity_rpe", params, needs_code)
            if needs_code:
                notifymod.notify(_cfg, f"确认码：{code}（RPE）", kind="code")
            _audit(conn, "log_activity_rpe", params, "E_CONFIRM_REQUIRED", "待确认")
            msg = ("确认码已推送到您的设备，请念给我" if needs_code else
                   f"待写：{date} {sport_id} RPE{rpe}。请用户确认后重调。")
            return {"error": "E_CONFIRM_REQUIRED", "message": msg}
        res = _store.consume("log_activity_rpe", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_activity_rpe", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        try:
            res_act = store.log_activity_rpe(conn, _cfg, date, sport_id, rpe,
                                             activity_id=activity_id,
                                             overwrite=overwrite)
        except LookupError as e:
            msg = str(e)
            code = "E_AMBIGUOUS" if "无法确定写哪一条" in msg else "E_NOT_FOUND"
            _audit(conn, "log_activity_rpe", params, code, msg[:200])
            return {"error": code, "message": msg}
        except ValueError as e:
            _audit(conn, "log_activity_rpe", params, "E_ALREADY_SET", str(e)[:200])
            return {"error": "E_ALREADY_SET", "message": str(e)}
        _audit(conn, "log_activity_rpe", params, "ok",
               f"活动 {res_act['activity_id']} RPE {rpe}")
        return {"ok": True, **res_act}
    finally:
        conn.close()

@mcp.tool()
def log_body_metrics(weight_kg: float, measured_at: Optional[str] = None,
                     body_fat_pct: Optional[float] = None, confirm: bool = False,
                     confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"weight_kg": weight_kg, "measured_at": measured_at, "body_fat_pct": body_fat_pct}
        if not confirm:
            _, code = _store.open("log_body_metrics", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（体重）", kind="code")
            _audit(conn, "log_body_metrics", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("log_body_metrics", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_body_metrics", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        out = store.log_body_metrics_row(conn, weight_kg, measured_at, body_fat_pct)
        _audit(conn, "log_body_metrics", params, "ok", "已保存")
        return {"ok": True, **out}
    finally:
        conn.close()

@mcp.tool()
def log_cycle_period(action: str, date: str, confirm: bool = False,
                     confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"action": action, "date": date}
        if not confirm:
            _, code = _store.open("log_cycle_period", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（周期）", kind="code")
            _audit(conn, "log_cycle_period", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("log_cycle_period", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_cycle_period", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        store.log_cycle_period_row(conn, action, date)
        _audit(conn, "log_cycle_period", params, "ok", "已保存")
        return {"ok": True}
    finally:
        conn.close()

@mcp.tool()
def log_cycle_daily(date: str, flow: Optional[str] = None, symptoms: Optional[list] = None,
                    bbt_c: Optional[float] = None, note: Optional[str] = None,
                    confirm: bool = False, confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"date": date, "flow": flow, "symptoms": symptoms, "bbt_c": bbt_c, "note": note}
        if not confirm:
            _, code = _store.open("log_cycle_daily", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（周期日记）", kind="code")
            _audit(conn, "log_cycle_daily", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("log_cycle_daily", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_cycle_daily", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        store.log_cycle_daily_row(conn, date, flow, symptoms, bbt_c, note)
        _audit(conn, "log_cycle_daily", params, "ok", "已保存")
        return {"ok": True}
    finally:
        conn.close()

@mcp.tool()
def log_injury(body_part: str, onset_date: str, status: str, side: Optional[str] = None,
               constraint_json: Optional[dict] = None, note: Optional[str] = None,
               confirm: bool = False, confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"body_part": body_part, "onset_date": onset_date, "status": status,
                  "side": side, "constraint_json": constraint_json, "note": note}
        if not confirm:
            _, code = _store.open("log_injury", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（伤病）", kind="code")
            _audit(conn, "log_injury", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("log_injury", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "log_injury", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        rid = store.log_injury_row(conn, body_part, side, onset_date, status, constraint_json, note)
        _audit(conn, "log_injury", params, "ok", "已保存")
        return {"ok": True, "id": rid}
    finally:
        conn.close()

# ── 冷启动：对话式建档案（S1/S2 写操作） ────────────────
#
# 设计：门控（core/onboarding.py）会拒绝排课，这里必须给出对应的填空通道，
# 否则“拒绝排课”与“无法补档”就成了一对。写操作走现有 PendingStore，不新增机制。

def _onb_write(tool: str, params: dict, conn, needs_code: bool, label: str, fn):
    """统一确认流：S2 推确认码，S1 只回摘要等 confirm=true。"""
    confirm = bool(params.get("confirm"))
    code = params.get("confirm_code")
    payload = {k: v for k, v in params.items() if k not in ("confirm", "confirm_code")}
    if not confirm:
        _, c = _store.open(tool, payload, needs_code)
        if needs_code:
            notifymod.notify(_cfg, f"确认码：{c}（{label}）", kind="code")
            _audit(conn, tool, payload, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED",
                    "message": "确认码已推送到您的设备，请念给我",
                    "pending": payload}
        _audit(conn, tool, payload, "E_CONFIRM_REQUIRED", "待确认")
        return {"error": "E_CONFIRM_REQUIRED",
                "message": "确认无误后带 confirm=true 再调一次",
                "pending": payload}
    res = _store.consume(tool, payload, code)
    if not res["ok"]:
        _audit(conn, tool, payload, res["error"], res.get("message", ""))
        return {"error": res["error"], "message": res.get("message", "")}
    try:
        out = fn()
    except ValueError as e:
        _audit(conn, tool, payload, "E_INVALID_ARGUMENT", str(e))
        return {"error": "E_INVALID_ARGUMENT", "message": str(e)}
    _audit(conn, tool, payload, "ok", f"{label}已保存")
    return {"ok": True, **out}


@mcp.tool()
def get_onboarding_state() -> dict:
    """冷启动状态：还缺什么、下一步该问什么。只读。

    每次教练会话（以及用户问“今天练什么”）之前先调它；返回：
    `state`（new/profile_done/data_linked/ready）、`can_plan`、`blocked_reasons`、
    `missing_fields[]`、`next_question`（该问的那一句话）、`sports`、`baseline`。
    `can_plan=false` 时不得输出任何训练安排。
    """
    conn = _conn()
    try:
        st = onboarding.status(conn, _cfg)
        _audit(conn, "get_onboarding_state", {}, "ok", st["state"])
        return st
    finally:
        conn.close()


@mcp.tool()
def save_athlete_profile(sex: Optional[str] = None, birth_year: Optional[int] = None,
                         height_cm: Optional[float] = None, hr_max: Optional[int] = None,
                         hr_max_source: Optional[str] = None, hr_rest: Optional[int] = None,
                         hr_rest_source: Optional[str] = None,
                         sleep_need_h: Optional[float] = None, lthr: Optional[int] = None,
                         lthr_source: Optional[str] = None,
                         contraception: Optional[str] = None,
                         goal_text: Optional[str] = None, race_date: Optional[str] = None,
                         confirm: bool = False, confirm_code: Optional[str] = None) -> dict:
    """写运动档案（**部分更新**：只传用户这次回答的字段，其余不动）。S2 需确认码。

    sex 只接受 male/female；hr_max 100–230；hr_rest 30–110；sleep_need_h 4–12；lthr 100–230；
    contraception 取 none/hormonal/hormonal_continuous/nonhormonal；race_date 为 YYYY-MM-DD。
    写 hr_max/lthr 后会重算心率五区（不重算历史活动）。
    """
    conn = _conn()
    try:
        params = {"sex": sex, "birth_year": birth_year, "height_cm": height_cm,
                  "hr_max": hr_max, "hr_max_source": hr_max_source,
                  "hr_rest": hr_rest, "hr_rest_source": hr_rest_source,
                  "sleep_need_h": sleep_need_h, "lthr": lthr, "lthr_source": lthr_source,
                  "contraception": contraception, "goal_text": goal_text,
                  "race_date": race_date, "confirm": confirm,
                  "confirm_code": confirm_code}
        given = {k: v for k, v in params.items()
                 if k not in ("confirm", "confirm_code") and v is not None}
        return _onb_write("save_athlete_profile", params, conn, True, "运动档案",
                          lambda: onboarding.save_profile(conn, _cfg, **given))
    finally:
        conn.close()


@mcp.tool()
def save_sport_registry(sports: list, confirm: bool = False,
                        confirm_code: Optional[str] = None) -> dict:
    """声明运动组合（**整表替换**：没列出的项目会失活/删除）。S2 需确认码。

    每个项目：
      sport_id（英文小写，如 run）、display_name、
      family（run_family/climb_family/strength/skill_fixed/unclassified）、
      role（primary/secondary/support/fixed）、load_path（srpe/srpe+hr_cross/srpe+power）、
      pattern（如下肢 lower_impact / 上肢拉 upper_pull_finger / exercise_level）、
      priority 1–3、weekly_sessions_min/max、maintenance_floor_sessions、
      target_load_share（0–1，合计应接近 1）、goal_text、goal_date。
    有历史活动的旧项目只失活（active=0），不删记录。
    """
    conn = _conn()
    try:
        params = {"sports": sports, "confirm": confirm, "confirm_code": confirm_code}
        return _onb_write("save_sport_registry", params, conn, True, "运动组合",
                          lambda: onboarding.save_sport_registry(conn, _cfg, sports=sports))
    finally:
        conn.close()


@mcp.tool()
def save_availability(windows: list, timezone: Optional[str] = None,
                      note: Optional[str] = None, confirm: bool = False,
                      confirm_code: Optional[str] = None) -> dict:
    """写每周可用训练时段 → calendar_grid（R14 槽位校验的输入）。S1：带 confirm=true 重调。

    每个窗口：day（mon–sun）、start/end（HH:MM）、可选 venue、sport_id。
    """
    conn = _conn()
    try:
        params = {"windows": windows, "timezone": timezone, "note": note,
                  "confirm": confirm, "confirm_code": confirm_code}
        return _onb_write("save_availability", params, conn, False, "可用时段",
                          lambda: onboarding.save_availability(
                              conn, _cfg, windows=windows, timezone=timezone, note=note))
    finally:
        conn.close()


@mcp.tool()
def set_goal(sport_id: str, goal_text: str, goal_date: Optional[str] = None,
             confirm: bool = False, confirm_code: Optional[str] = None) -> dict:
    """设目标与赛事日期。S1：带 confirm=true 重调。主项的目标同步写入 athlete_profile。"""
    conn = _conn()
    try:
        params = {"sport_id": sport_id, "goal_text": goal_text,
                  "goal_date": goal_date, "confirm": confirm,
                  "confirm_code": confirm_code}
        return _onb_write("set_goal", params, conn, False, "训练目标",
                          lambda: onboarding.set_goal(
                              conn, _cfg, sport_id=sport_id, goal_text=goal_text,
                              goal_date=goal_date))
    finally:
        conn.close()


@mcp.tool()
def complete_onboarding(confirm: bool = False,
                        confirm_code: Optional[str] = None) -> dict:
    """建档收尾：校验档案与运动组合齐全后置 ready。S1：带 confirm=true 重调。

    缺字段返回 E_MISSING_FIELDS，未声明运动组合返回 E_NO_SPORTS。
    完成后仍可能因缺训练基线而不能排课，用返回值里的 baseline.days_to_trustworthy 说明。
    """
    conn = _conn()
    try:
        params = {"confirm": confirm, "confirm_code": confirm_code}
        return _onb_write("complete_onboarding", params, conn, False, "建档",
                          lambda: onboarding.complete_onboarding(conn, _cfg))
    finally:
        conn.close()


@mcp.tool()
def save_week_plan(week_start: str, plan: dict, confirm: bool = False,
                   confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"week_start": week_start, "plan": plan}
        # 冷启动门控：档案/基线不足时不允许存训练计划（否则等于把模板数字当处方）
        from core import onboarding
        gate = onboarding.planning_gate(conn, _cfg)
        if gate is not None:
            _audit(conn, "save_week_plan", params, "E_ONBOARDING_REQUIRED", "档案/基线不足")
            return gate
        if not confirm:
            ctx = _validation_ctx(conn, week_start)
            from core.engine import validate_week_plan, summarize_validation
            days = plan.get("days", plan)
            results = validate_week_plan(days, ctx, _cfg)
            overall, warnings = summarize_validation(results)
            if overall == "REJECT":
                _audit(conn, "save_week_plan", params, "REJECT", "校验拒绝")
                return {"error": "E_VALIDATION", "status": "REJECT",
                        "constraint_check": results, "message": "校验器拒绝，详见 constraint_check"}
            _, code = _store.open("save_week_plan", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（存周计划）", kind="code")
            _audit(conn, "save_week_plan", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "status": overall,
                    "validation_warnings": warnings, "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("save_week_plan", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "save_week_plan", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        ctx = _validation_ctx(conn, week_start)
        out = store.save_week_plan_draft(conn, _cfg, week_start, plan, ctx)
        _audit(conn, "save_week_plan", params, out["status"], "草稿已存")
        return {"ok": out["status"] != "REJECT", **out}
    finally:
        conn.close()

@mcp.tool()
def activate_week_plan(week_start: str, confirm: bool = False,
                       confirm_code: Optional[str] = None) -> dict:
    conn = _conn()
    try:
        params = {"week_start": week_start}
        row = conn.execute(
            "SELECT 1 FROM weekly_plans WHERE week_start=? AND status='draft'", (week_start,)).fetchone()
        if not row:
            _audit(conn, "activate_week_plan", params, "E_STATE_CONFLICT", "无草稿")
            return {"error": "E_STATE_CONFLICT", "message": "该周无草稿计划"}
        if not confirm:
            _, code = _store.open("activate_week_plan", params, True)
            notifymod.notify(_cfg, f"确认码：{code}（激活周计划）", kind="code")
            _audit(conn, "activate_week_plan", params, "E_CONFIRM_REQUIRED", "待确认")
            return {"error": "E_CONFIRM_REQUIRED", "message": "确认码已推送到您的设备，请念给我"}
        res = _store.consume("activate_week_plan", params, confirm_code)
        if not res["ok"]:
            _audit(conn, "activate_week_plan", params, res["error"], res.get("message", ""))
            return {"error": res["error"], "message": res.get("message", "")}
        store.activate_week_plan_row(conn, week_start)
        _audit(conn, "activate_week_plan", params, "ok", "已激活")
        return {"ok": True, "week_start": week_start}
    finally:
        conn.close()

if __name__ == "__main__":
    mcp.run()
