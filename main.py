from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

from core import db as dbmod
from core import store
from core import daily as dailymod
from core.config import load_config, resolve

def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")

def cmd_init(cfg, args=None):
    res = dbmod.init_db(cfg)
    print(f"integrity_check {res}, schema_version={dbmod.SCHEMA_VERSION}")
    print("下一步：python main.py profile init 注册运动档案；然后 python main.py sync ...")

def cmd_sync(cfg, args):
    conn = dbmod.get_conn(cfg)
    try:
        imported = 0
        if args.csv:
            from ingest import csv_import
            p = csv_import.find_activities_csv(args.csv)
            if not p:
                print(f"未在 {args.csv} 找到 activities.csv")
            else:
                acts = csv_import.import_activities_csv(p)
                for a in acts:
                    store.insert_activity(conn, cfg, a)
                    imported += 1
                print(f"CSV 导入 {imported} 条活动（{p}）")
        elif args.fit:
            from ingest import fit_parser
            folder = Path(args.fit)
            files = sorted(folder.rglob("*.fit")) if folder.is_dir() else [folder]
            for f in files:
                try:
                    arch = resolve(cfg, cfg["paths"]["fit_archive"])
                    dest = arch / datetime.now().strftime("%Y/%m") / f.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copy2(f, dest)
                    act = fit_parser.parse_fit(dest)
                    if act.get("start_time"):
                        store.insert_activity(conn, cfg, act)
                        imported += 1
                except Exception as e:
                    print(f"跳过 {f.name}: {e}")
            print(f"FIT 导入 {imported} 条活动")
        else:
            try:
                if getattr(args, "full", True):
                    # 全量：插件全部只读工具 + 原始存档 + FIT 分段
                    from ingest import plugin_full
                    end = datetime.now().date()
                    start = end - timedelta(days=max(1, args.days) - 1)
                    rep = plugin_full.run(
                        start.isoformat(), end.isoformat(), 1,
                        bool(getattr(args, "download_fit", False)),
                        plugin_full.DEFAULTS["node"], plugin_full.DEFAULTS["mcp_js"],
                        plugin_full.DEFAULTS["session"], plugin_full.DEFAULTS["username"],
                        plugin_full.DEFAULTS["region"], plugin_full.DEFAULTS["account"],
                        plugin_full.DEFAULTS["fit_dir"])
                    print(json.dumps({k: rep[k] for k in (
                        "start", "end", "days", "activities", "inserted", "splits",
                        "sleep_stage_days", "hrv_reading_days", "stress_series_days",
                        "battery_series_days", "metric_rows", "raw_written", "raw_bytes")},
                        ensure_ascii=False, indent=2))
                    if rep["tools_failed"]:
                        print(f"未成功的工具调用：{rep['tools_failed'][:5]}")
                else:
                    from ingest import plugin_bridge
                    end = datetime.now().date()
                    start = end - timedelta(days=args.days)
                    plugin_bridge.main([
                        "--start", start.isoformat(), "--end", end.isoformat(),
                        "--activities", str(args.days), "--insert-activities",
                    ])
            except Exception as e:
                print(f"插件同步失败（{e}）。请用 --fit 或 --csv 导入。")
                sys.exit(1)
        conn.execute("INSERT INTO meta(key,value) VALUES('last_sync_at',?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (_now(),))
        conn.commit()
        print("同步完成。可运行：python main.py prompt 查看教练提示词；python main.py serve 启动 MCP。")
    finally:
        conn.close()

def cmd_health(cfg, args=None):
    from ingest import health_fit_parser, wellness_csv_import
    from ingest.zip_util import materialize
    conn = dbmod.get_conn(cfg)
    try:
        with materialize(args.fit) as folder:
            n_fit = len(list(folder.rglob("*.fit"))) if folder.is_dir() else 0
            n_csv = len(list(folder.rglob("*.csv"))) if folder.is_dir() else 0
            rows = {}
            n_week = 0
            if n_fit:
                rows.update(health_fit_parser.import_health_dir(str(folder), conn))
            if n_csv:
                rows.update(wellness_csv_import.import_wellness(str(folder), conn))
                n_week = wellness_csv_import.import_sleep_weekly(str(folder), conn)
        print(f"健康数据导入 {len(rows)} 天 → daily_metrics（FIT {n_fit} 个 / CSV {n_csv} 个）")
        if n_week:
            print(f"周聚合睡眠导入 {n_week} 周 → sleep_weekly")
        if not rows:
            print("未解析到数据：请先用 python -m ingest.health_fit_parser <某FIT> 查看字段结构")
    finally:
        conn.close()

def cmd_today(cfg, args=None):
    from datetime import date as _date

    from ml.today import today as _today

    day = getattr(args, "date", None) or _date.today().isoformat()
    conn = dbmod.get_conn(cfg)
    try:
        r = _today(conn, cfg, day)
    finally:
        conn.close()

    # 冷启动门控：不给任何时长/AU/配速，只说缺什么、怎么补
    if r.get("error") == "E_ONBOARDING_REQUIRED":
        st = r.get("onboarding") or {}
        print(f"{r['日期']} {r['星期']}  |  {r['error']}")
        print(f"状态：{st.get('label')}（state={st.get('state')}）")
        for m in st.get("missing_fields") or []:
            print(f"  缺少  {m['label']:<14} {m['why']}")
        base = st.get("baseline") or {}
        if base:
            print(f"  基线  带负荷训练日 {base.get('load_days', 0)} 天"
                  f"（需 ≥ {base.get('required_days')}）"
                  f"  来源 {base.get('source')}")
        print(f"下一步：{st.get('next_action')}")
        raise SystemExit(2)

    st = r["状态"]
    print(f"{r['日期']} {r['星期']}  |  诊断 {r['诊断']}  |  模板 {r['模板']}")
    print(f"CTL {st['CTL']}  ATL {st['ATL']}  TSB {st['TSB']}  "
          f"ACWR {st['ACWR']}  Readiness {st['Readiness']}")
    print(f"训练预测 {r['训练预测'] or '无'}  |  调整 {r['调整'] or '无'}")
    print(f"周预算 {r['周预算_AU']} AU（{r.get('预算基准') or 'ctl'}）"
          f"  |  周课量 {r.get('周课量_AU') or 0} AU")
    for w in r.get("计划告警") or []:
        print(f"⚠ {w}")
    print("-" * 56)
    for s in r["今日安排"]:
        if "说明" in s and "项目" not in s:
            print(s["说明"])
            continue
        print(f"{s['项目']:<8} {s['时长_min']} min  RPE {s['RPE']}  "
              f"AU {s['AU']}  结构 {s['结构'] or '-'}")
        if s["说明"]:
            print(f"         {s['说明']}")

def _ensure_subjective_cols(conn):
    have = {r[1] for r in conn.execute("PRAGMA table_info(subjective)")}
    for col, ddl in (("alcohol_units", "REAL"), ("caffeine_mg", "REAL"),
                     ("stress", "INTEGER")):
        if col not in have:
            conn.execute(f"ALTER TABLE subjective ADD COLUMN {col} {ddl}")
    conn.commit()

def cmd_subjective(cfg, args=None):
    from datetime import date as _date
    day = args.date or _date.today().isoformat()
    if not (0 <= args.soreness <= 10):
        print("soreness 必须在 0-10"); return
    if not (1 <= args.sleep_feel <= 5):
        print("sleep_feel 必须在 1-5"); return
    if args.stress is not None and not (1 <= args.stress <= 5):
        print("stress 必须在 1-5"); return
    conn = dbmod.get_conn(cfg)
    try:
        _ensure_subjective_cols(conn)
        store.upsert_subjective(conn, day, args.soreness, args.sleep_feel,
                                args.note, args.injury,
                                alcohol_units=args.alcohol,
                                caffeine_mg=args.caffeine, stress=args.stress)
        try:
            dailymod.compute_engine_daily(conn, cfg, day)
        except Exception as e:
            print(f"引擎日算失败（不影响标签）：{e}")
        n = conn.execute("SELECT COUNT(*) FROM subjective").fetchone()[0]
        extra = []
        if args.alcohol is not None:
            extra.append(f"酒精 {args.alcohol} 杯")
        if args.caffeine is not None:
            extra.append(f"咖啡因 {args.caffeine:.0f} mg")
        if args.stress is not None:
            extra.append(f"压力 {args.stress}/5")
        print(f"已记录 {day}：酸痛 {args.soreness}/10，睡眠感受 {args.sleep_feel}/5，"
              f"伤病 {bool(args.injury)}" + ("，" + "，".join(extra) if extra else ""))
        print(f"累计主观标签 {n} 天（≥120 天可训基线）")
    finally:
        conn.close()

def cmd_labels(cfg, args=None):
    from ingest import fit_labels
    conn = dbmod.get_conn(cfg)
    try:
        n = fit_labels.import_fit_labels(args.fit, conn)
        days = conn.execute(
            "SELECT COUNT(DISTINCT date) FROM activity_labels").fetchone()[0]
        print(f"从 FIT 回填活动标签 {n} 条 → activity_labels，覆盖 {days} 个活动日")
        if days < 120:
            print(f"提示：{days} 天 < 120，暂不足以训基线；继续用 subjective 每日记录")
    finally:
        conn.close()

def _upsert_daily(conn, s: dict):
    conn.execute(
        "INSERT INTO daily_metrics(source, date, resting_hr, stress_daily_avg, hrv_last_night, "
        "hrv_baseline, sleep_hours, sleep_deep_h, sleep_light_h, sleep_rem_h, sleep_awake_h) "
        "VALUES('garmin',?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source, date) DO UPDATE SET "
        "resting_hr=excluded.resting_hr, stress_daily_avg=excluded.stress_daily_avg, "
        "hrv_last_night=excluded.hrv_last_night, hrv_baseline=excluded.hrv_baseline, "
        "sleep_hours=excluded.sleep_hours, sleep_deep_h=excluded.sleep_deep_h, "
        "sleep_light_h=excluded.sleep_light_h, sleep_rem_h=excluded.sleep_rem_h, "
        "sleep_awake_h=excluded.sleep_awake_h",
        (s.get("date"), s.get("resting_hr"), s.get("stress_daily_avg"),
         s.get("hrv_last_night"), s.get("hrv_baseline"),
         s.get("sleep_hours"), s.get("sleep_deep_h"), s.get("sleep_light_h"),
         s.get("sleep_rem_h"), s.get("sleep_awake_h")))
    conn.commit()

def cmd_serve(cfg, args=None):
    from mcp_server.tools import mcp
    mcp.run()

def cmd_task(cfg, args=None):
    if args is not None and getattr(args, "only", None) == "backup":
        print(f"备份完成：{dbmod.backup(cfg)}")
        return
    conn = dbmod.get_conn(cfg)
    try:
        today = datetime.now().date()
        for i in range(30):
            d = (today - timedelta(days=i)).isoformat()
            try:
                dailymod.compute_engine_daily(conn, cfg, d)
            except Exception:
                continue
        try:
            dest = dbmod.backup(cfg)
            print(f"备份完成：{dest}")
        except Exception as e:
            print(f"备份失败（阻断性告警）：{e}")
            sys.exit(1)
        print("夜间任务完成")
    finally:
        conn.close()

def cmd_backup(cfg, args=None):
    print(f"备份完成：{dbmod.backup(cfg)}")

def cmd_verify(cfg, args):
    r = dbmod.verify(cfg, args.db)
    print(json.dumps(r, ensure_ascii=False, indent=2))

ROLE_ALIAS = {"主项": "primary", "次项": "secondary", "支撑": "support",
              "固定": "fixed", "固定项": "fixed", "primary": "primary",
              "secondary": "secondary", "support": "support", "fixed": "fixed"}
SPORT_DEFAULTS = {
    "run": ("跑步", "run_family", "srpe+hr_cross", "lower_impact"),
    "strength": ("力量", "strength", "srpe", "exercise_level"),
    "other": ("其他", "unclassified", "srpe", "unclassified"),
}


def _ask(prompt, default=None, cast=None, check=None):
    """交互问答：回车保留默认值；非法输入重问（最多 3 次）。"""
    shown = f" [当前 {default}]" if default not in (None, "") else ""
    for _ in range(3):
        raw = input(f"{prompt}{shown}：").strip()
        if not raw:
            return default
        try:
            value = cast(raw) if cast else raw
        except (TypeError, ValueError):
            print("  输入格式不对，再试一次")
            continue
        if check:
            ok, msg = check(value)
            if not ok:
                print(f"  {msg}")
                continue
        return value
    return default


def _ask_choice(prompt, choices, default=None):
    return _ask(f"{prompt}（{'/'.join(choices)}）", default,
                lambda x: x.strip().lower(),
                check=lambda v: (v in choices, f"只能是 {'/'.join(choices)}"))


def _in_range(lo, hi):
    return lambda v: (lo <= v <= hi, f"应在 {lo}–{hi} 之间")


def _safe_date(text):
    try:
        from datetime import date as _date
        return _date.fromisoformat(str(text)[:10]).isoformat()
    except (TypeError, ValueError):
        return None


def _parse_sports(text):
    """`run=主项,strength=支撑` → save_sport_registry 的 sports[]。"""
    out = []
    for i, item in enumerate(str(text).replace("，", ",").split(",")):
        item = item.strip()
        if not item:
            continue
        sid, _, role_raw = item.partition("=")
        sid = sid.strip().lower()
        role = ROLE_ALIAS.get(role_raw.strip(),
                              "primary" if (i == 0 and not role_raw) else "support")
        display, family, load_path, pattern = SPORT_DEFAULTS.get(
            sid, (sid, "unclassified", "srpe", "unclassified"))
        out.append({"sport_id": sid, "display_name": display, "family": family,
                    "role": role, "load_path": load_path, "pattern": pattern,
                    "priority": min(3, i + 1)})
    return out


def _profile_wizard(cfg, conn) -> dict:
    """交互式问卷。回车＝保留现值；sex 必填（它决定周期/RED-S 与睡眠口径）。"""
    prof = conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone()
    cur = dict(prof) if prof else {}
    print("=== 运动档案向导（回车保留默认/现值）===")

    print("\n[1/4 身份]")
    sex = _ask_choice("生理性别（必填）", ("male", "female"), cur.get("sex"))
    if not sex:
        print("✗ 生理性别必填：不能用默认值代替一个会影响周期判定的字段")
        raise SystemExit(2)
    birth = _ask("出生年（四位）", cur.get("birth_year"), int, _in_range(1900, 2025))
    height = _ask("身高 cm", cur.get("height_cm"), float, _in_range(120, 230))
    tz = _ask("时区", "Asia/Shanghai")

    print("\n[2/4 生理锚点]")
    hr_max = _ask("最大心率 HRmax（没有就回车，稍后做递升测试）",
                  cur.get("hr_max"), int, _in_range(100, 230))
    hr_rest = _ask("静息心率 HRrest（晨起未起床时）", cur.get("hr_rest"), int,
                   _in_range(30, 110))
    sleep = _ask("每晚睡多久算睡够（h）", cur.get("sleep_need_h") or 7.5, float,
                 _in_range(4, 12))
    lthr = _ask("乳酸阈心率 LTHR（30 min TT 后 20 min 均心率；回车=按历史估计）",
                cur.get("lthr"), int, _in_range(100, 230))
    contra = _ask_choice("避孕方式", ("none", "hormonal", "hormonal_continuous",
                                     "nonhormonal"), cur.get("contraception") or "none")

    print("\n[3/4 目标]")
    goal = _ask("目标（如：半马 1:25）", cur.get("goal_text"))
    race = _ask("目标赛事日期 YYYY-MM-DD（回车跳过）", cur.get("race_date"),
                None, check=lambda v: (bool(_safe_date(v)), "要 YYYY-MM-DD"))

    print("\n[4/4 运动组合与可用时段]")
    active = [r["sport_id"] for r in conn.execute(
        "SELECT sport_id FROM sport_registry WHERE active=1 ORDER BY priority")]
    print(f"  当前项目：{', '.join(active) or '无'}")
    sports_text = _ask("项目与角色（如 run=主项,strength=支撑；回车保留现有）", None)
    return {
        "sex": sex, "birth_year": birth, "height_cm": height, "timezone": tz,
        "hr_max": hr_max, "hr_rest": hr_rest, "sleep_need_h": sleep,
        "lthr": lthr, "contraception": contra,
        "goal_text": goal, "race_date": _safe_date(race) if race else None,
        "sports_text": sports_text,
        "windows": [{"day": d, "start": "19:00", "end": "20:30"}
                    for d in ("mon", "tue", "wed", "thu", "fri")]
                   + [{"day": d, "start": "08:00", "end": "10:00"}
                      for d in ("sat", "sun")],
    }


def cmd_profile(cfg, args):
    """建/改运动档案。

    非交互（脚本、文档示例）必须显式给 `--sex`：原来默认写 female，
    等于替用户编了一个会影响周期与 RED-S 判定的字段。
    """
    from core import onboarding

    conn = dbmod.get_conn(cfg)
    try:
        explicit = any(getattr(args, k, None) is not None for k in (
            "sex", "birth_year", "height_cm", "hr_max", "hr_rest", "sleep_need_h",
            "lthr", "contraception", "goal_text", "race_date", "sports", "timezone"))
        interactive = bool(getattr(args, "interactive", False)) or (
            not explicit and sys.stdin.isatty())

        if interactive:
            answers = _profile_wizard(cfg, conn)
            fields = {k: answers[k] for k in (
                "sex", "birth_year", "height_cm", "hr_max", "hr_rest",
                "sleep_need_h", "lthr", "contraception", "goal_text", "race_date")
                if answers.get(k) is not None}
            sports_text = answers.get("sports_text")
            windows = answers.get("windows")
            tz = answers.get("timezone")
        else:
            if not getattr(args, "sex", None):
                print("✗ 非交互模式必须显式指定 --sex male|female")
                print("  例：python main.py profile init --sex male --hr-max 194 --hr-rest 51")
                print("  交互问卷：python main.py profile init --interactive")
                raise SystemExit(2)
            fields = {k: getattr(args, k) for k in (
                "sex", "birth_year", "height_cm", "hr_max", "hr_rest",
                "sleep_need_h", "lthr", "contraception", "goal_text", "race_date")
                if getattr(args, k, None) is not None}
            sports_text = getattr(args, "sports", None)
            windows = None
            tz = getattr(args, "timezone", None)

        try:
            out = onboarding.save_profile(conn, cfg, **fields)
        except ValueError as e:
            print(f"E_INVALID_ARGUMENT：{e}")
            raise SystemExit(2)
        print(f"档案已保存：{', '.join(out['saved'])}")
        zones = out.get("zones") or {}
        if zones.get("anchor"):
            print(f"心率五区：{zones.get('model')} 口径，锚点 {zones['anchor']} bpm"
                  f"（来源 `{zones.get('lthr_source') or '-'}`）"
                  + ("；⚠ 锚点是估计值，建议做一次 30 min TT" if zones.get("provisional") else ""))

        if sports_text:
            try:
                onboarding.save_sport_registry(conn, cfg, sports=_parse_sports(sports_text))
                print(f"运动组合：{sports_text}")
            except ValueError as e:
                print(f"E_INVALID_ARGUMENT（运动组合）：{e}")
                raise SystemExit(2)

        avail = windows or None
        if not avail and getattr(args, "availability", None):
            from pathlib import Path as _P
            raw = args.availability
            try:
                avail = (json.loads(raw) if raw.strip().startswith("[")
                         else json.loads(_P(raw).read_text(encoding="utf-8")))
            except (ValueError, OSError) as e:
                print(f"E_INVALID_ARGUMENT（可用时段）：{e}")
                raise SystemExit(2)
        if avail:
            try:
                onboarding.save_availability(conn, cfg, windows=avail, timezone=tz)
                print("可用时段：已写入 calendar_grid")
            except ValueError as e:
                print(f"E_INVALID_ARGUMENT（可用时段）：{e}")
                raise SystemExit(2)

        # 状态在运动组合/可用时段写完之后再取，否则永远显示「还没声明项目」
        st = onboarding.status(conn, cfg)
        print(f"\n冷启动状态：{st['label']}（{st['state']}）  can_plan={st['can_plan']}")
        if st["blocked_reasons"]:
            print(f"  还差：{', '.join(st['blocked_reasons'])}")
        print(f"下一步：{st['next_action']}")
        print("数据来源（garmin/coros）在 config.toml 的 [source] / [garmin_plugin] 里配，"
              "配好后跑 python main.py sync")
    finally:
        conn.close()


def cmd_zones(cfg, args):
    """查看/切换心率五区口径，并按新边界重算历史活动的强度分布。"""
    from core import hr_zones, calibration
    conn = dbmod.get_conn(cfg)
    try:
        hr_zones.ensure_columns(conn)
        if args.estimate:
            est = hr_zones.estimate_lthr(conn, hr_max=hr_zones.profile(conn).get("hr_max"), cfg=cfg)
            print(json.dumps(est, ensure_ascii=False, indent=2))
            return
        if not args.apply:
            print(hr_zones.render(conn, cfg))
            print()
            print("锚点校准状态：")
            print(calibration.render(conn, cfg))
            if args.lthr or args.model:
                print("\n（未加 --apply：以上仍是当前档案。加 --apply 才会写库并重算历史）")
            return
        res = hr_zones.apply(conn, cfg, lthr=args.lthr, model=args.model,
                             source=args.source, recompute=not args.no_backfill)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print()
        print(hr_zones.render(conn, cfg))
    finally:
        conn.close()


def cmd_anchors(cfg, args):
    """两个锚点（LTHR / VDOT）的校准等级与重算。"""
    from core import calibration, paces
    conn = dbmod.get_conn(cfg)
    try:
        if args.reanchor:
            res = paces.reanchor(conn, save=not args.dry_run)
            if not res.get("available"):
                print(f"无法重算：{res.get('reason')}")
                return
            print(f"合成 VDOT：{res['vdot_point']}（区间 {res['vdot_lo']}–{res['vdot_hi']}）"
                  + ("  证据冲突" if res.get("conflict") else ""))
            if not args.dry_run:
                print(f"已写入 meta['pace_anchor']（等级 T{res['tier']}）")
        if args.show_paces:
            paces._show(conn)
            return
        print(calibration.render(conn, cfg))
    finally:
        conn.close()

def _int(s):
    try:
        return int(s)
    except ValueError:
        return 0

def _float(s):
    try:
        return float(s)
    except ValueError:
        return 0.0

def cmd_onboarding(cfg, args=None):
    """冷启动建档：看状态、声明运动组合、收尾。

    对话里可走 6 个 MCP 工具（save_athlete_profile 等）；这个命令是 CLI 对等面，
    供没有接 LLM 或不方便推确认码的场景使用。
    """
    from core import onboarding
    conn = dbmod.get_conn(cfg)
    try:
        acted = False
        if getattr(args, "sports", None):
            raw = args.sports
            if raw.strip().startswith("["):
                sports = json.loads(raw)
            else:
                sports = json.loads(open(raw, encoding="utf-8").read())
            try:
                out = onboarding.save_sport_registry(conn, cfg, sports=sports)
            except ValueError as e:
                print(f"E_INVALID_ARGUMENT：{e}")
                raise SystemExit(2)
            print(f"运动组合已写入：{', '.join(out['declared'])}")
            if out["deactivated"]:
                print(f"  失活（有历史活动，保留记录）：{', '.join(out['deactivated'])}")
            if out["deleted"]:
                print(f"  删除（无历史活动）：{', '.join(out['deleted'])}")
            for w in out["warnings"]:
                print(f"  ⚠ {w}")
            acted = True
        if getattr(args, "complete", False):
            out = onboarding.complete_onboarding(conn, cfg)
            if out.get("error"):
                print(f"{out['error']}：{out['message']}")
                raise SystemExit(2)
            print(out["message"])
            acted = True

        st = onboarding.status(conn, cfg)
        if acted:
            print()
        print(f"冷启动状态：{st['label']}（state={st['state']}）  can_plan={st['can_plan']}")
        if st["blocked_reasons"]:
            print(f"  阻断：{', '.join(st['blocked_reasons'])}")
        for m in st["missing_fields"]:
            print(f"  缺少  {m['label']:<14} {m['why']}")
        combo = ('已确认' if st['sports']['declared'] else '未声明（当前是 db/seed.sql 的种子默认值）')
        print(f"  运动组合：{combo}" + (f"（{', '.join(st['sports']['active'])}）"
                                         if st['sports']['declared'] else ""))
        b = st["baseline"]
        print(f"  基线：带负荷训练日 {b['load_days']} 天（需 ≥{b['required_days']}，"
              f"可信 {onboarding.TRUST_BASELINE_DAYS} 天）  来源 {b['source']}")
        if st.get("next_question"):
            print(f"下一步问：{st['next_question']}")
        print(f"下一步：{st['next_action']}")
    finally:
        conn.close()

def cmd_prompt(cfg, args=None):
    conn = dbmod.get_conn(cfg)
    try:
        from coach import context_builder
        print(context_builder.build_system_prompt(cfg, conn))
    finally:
        conn.close()

def cmd_notify(cfg, args):
    from mcp_server import notify
    notify.notify(cfg, "这是一条测试通知", kind="code")
    print("已发送测试通知")

def cmd_tool(cfg, args):
    conn = dbmod.get_conn(cfg)
    try:
        name = args.name
        if name == "get_daily_brief":
            result = dailymod.build_daily_brief(conn, cfg, args.date)
        elif name == "get_sync_status":
            brief = dailymod.build_daily_brief(conn, cfg)
            row = conn.execute("SELECT value FROM meta WHERE key='last_sync_at'").fetchone()
            result = {
                "last_sync_at": row["value"] if row else None,
                "feeding": brief["data_quality"]["feeding"],
                "activity_count": conn.execute("SELECT COUNT(*) c FROM activities").fetchone()["c"],
                "strength_count": conn.execute("SELECT COUNT(*) c FROM strength_sessions").fetchone()["c"],
            }
        elif name == "get_activities":
            start = (datetime.now().date() - timedelta(days=14)).isoformat()
            rows = conn.execute(
                "SELECT id, substr(start_time,1,10) AS date, sport_id, duration_min, distance_km, "
                "avg_hr, rpe, srpe_au, hr_trimp, load_final, load_path_used, intensity_domain, "
                "mismatch_flag FROM activities WHERE start_time>=? ORDER BY start_time", (start,)).fetchall()
            result = [dict(r) for r in rows]
        elif name == "get_audit_log":
            start = (datetime.now() - timedelta(days=30)).isoformat(timespec="seconds")
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE ts>=? ORDER BY ts DESC LIMIT 500", (start,)).fetchall()
            result = [dict(r) for r in rows]
        elif name == "get_learning_status":
            result = {"entries": learning.learning_status(conn)}
        elif name == "get_cycle_status":
            periods = [dict(r) for r in conn.execute(
                "SELECT start_date, end_date FROM cycle_periods ORDER BY start_date").fetchall()]
            from core import cycle as cyclemod
            result = {"prediction": cyclemod.predict(datetime.now().date(), periods),
                      "flags": cyclemod.evaluate_flags(periods, datetime.now().date(), cfg)}
        else:
            print("CLI 降级支持：get_daily_brief / get_sync_status / get_activities / "
                  "get_audit_log / get_learning_status / get_cycle_status")
            sys.exit(1)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    finally:
        conn.close()

def main(argv=None):
    p = argparse.ArgumentParser(prog="coach", description="佳明运动手表 AI 教练")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="初始化数据库")

    sp = sub.add_parser("sync", help="同步数据")
    sp.add_argument("--csv", help="Garmin 导出 CSV 目录（含 activities.csv）")
    sp.add_argument("--fit", help=".fit 文件目录（Garmin Express）")
    sp.add_argument("--days", type=int, default=60)
    sp.add_argument("--full", dest="full", action="store_true", default=True,
                    help="全量采集：插件全部只读工具 + 原始存档 + FIT 分段（默认开启）")
    sp.add_argument("--legacy", dest="full", action="store_false",
                    help="旧的最小采集路径（只有日指标 + 活动摘要）")
    sp.add_argument("--download-fit", action="store_true", help="缺 FIT 时从插件下载")

    sub.add_parser("serve", help="启动 MCP stdio 服务")

    tk = sub.add_parser("task", help="夜间任务管线")
    tk.add_argument("--only", choices=["backup"], help="只执行备份步骤")

    sub.add_parser("backup", help="备份数据库")

    vp = sub.add_parser("verify", help="校验数据库")
    vp.add_argument("--db", help="指定 db 文件路径")

    pp = sub.add_parser("profile", help="初始化/更新运动档案")
    pp.add_argument("action", nargs="?", default="init", help="init / update（可省略）")
    pp.add_argument("--interactive", action="store_true",
                    help="交互问卷（默认在有终端时进入）")
    # 非交互模式：必须显式 --sex，其余可缺（缺的字段保持原值/留空）
    pp.add_argument("--sex", choices=["male", "female"])
    pp.add_argument("--birth-year", type=int, dest="birth_year")
    pp.add_argument("--height-cm", type=float, dest="height_cm")
    pp.add_argument("--hr-max", type=int, dest="hr_max")
    pp.add_argument("--hr-rest", type=int, dest="hr_rest")
    pp.add_argument("--sleep-need-h", type=float, dest="sleep_need_h")
    pp.add_argument("--lthr", type=int)
    pp.add_argument("--contraception",
                    choices=["none", "hormonal", "hormonal_continuous", "nonhormonal"])
    pp.add_argument("--goal-text", dest="goal_text")
    pp.add_argument("--race-date", dest="race_date")
    pp.add_argument("--timezone")
    pp.add_argument("--sports", help="运动组合，如 run=主项,strength=支撑")
    pp.add_argument("--availability", help="可用时段 JSON（内联或 .json 路径）")

    zp = sub.add_parser("zones", help="查看/切换心率五区（默认乳酸阈口径）")
    zp.add_argument("--model", choices=["lthr", "hrmax"], help="切换口径")
    zp.add_argument("--lthr", type=int, help="实测乳酸阈心率 bpm")
    zp.add_argument("--set-lthr", type=int, dest="lthr", help="同 --lthr（可读性别名）")
    zp.add_argument("--source", help="锚点来源，如 field_test:30min_tt")
    zp.add_argument("--apply", action="store_true", help="写库并按新边界重算历史")
    zp.add_argument("--no-backfill", action="store_true", help="只改档案，不重算历史活动")
    zp.add_argument("--estimate", action="store_true", help="打印 LTHR 估计明细")

    ap = sub.add_parser("anchors", help="锚点校准等级（LTHR / VDOT）与重算")
    ap.add_argument("--reanchor", action="store_true", help="重算 VDOT 锚点（稳态反解 + 最好成绩下界）")
    ap.add_argument("--dry-run", action="store_true", help="配合 --reanchor：只打印不写库")
    ap.add_argument("--show-paces", action="store_true", help="打印当前配速表")

    sub.add_parser("prompt", help="打印编译后的教练系统提示词")

    ob = sub.add_parser("onboarding", help="冷启动建档：看状态 / 声明运动组合 / 收尾")
    ob.add_argument("--sports", help="运动组合 JSON（内联或 .json 文件路径），整表替换")
    ob.add_argument("--complete", action="store_true", help="校验齐全后置 ready")
    ob.set_defaults(func=cmd_onboarding)

    np = sub.add_parser("notify", help="测试通知")
    np.add_argument("--test", action="store_true")

    tp = sub.add_parser("tool", help="CLI 降级调用只读工具")
    tp.add_argument("name")
    tp.add_argument("--date")
    tp.add_argument("--sport")
    tp.add_argument("--json-out", action="store_true")

    hp = sub.add_parser("health", help="导入健康数据 FIT（睡眠/HRV/RHR/压力）")
    hp.add_argument("--fit", required=True, help="健康 FIT 目录（导出健康数据）")

    tp = sub.add_parser("today", help="今日训练安排（按当前状态 + 训练预测）")
    tp.add_argument("--date", default=None, help="默认今天")
    tp.set_defaults(func=cmd_today)

    sb = sub.add_parser("subjective", help="记录当日主观状态（酸痛 0-10 / 睡眠感受 1-5）")
    sb.add_argument("--date", default=None, help="默认今天")
    sb.add_argument("--soreness", type=int, required=True, help="酸痛 0-10（0 无，5 明显，10 极限）")
    sb.add_argument("--sleep-feel", type=int, required=True, dest="sleep_feel",
                    help="睡眠感受 1-5（1 很差，3 一般，5 很好）")
    sb.add_argument("--injury", action="store_true", help="今日有疼痛/伤病")
    sb.add_argument("--note", default=None)
    sb.add_argument("--alcohol", type=float, default=None,
                    help="酒精标准杯数（1 杯≈14g 纯酒精）")
    sb.add_argument("--caffeine", type=float, default=None, help="咖啡因毫克")
    sb.add_argument("--stress", type=int, default=None, help="主观压力 1-5（5 最高）")

    lb = sub.add_parser("labels", help="从活动 FIT 回填佳明手动评价（RPE/Feel）")
    lb.add_argument("--fit", required=True, help="活动 FIT 目录（解压后的 .fit）")

    args = p.parse_args(argv)
    cfg = load_config()

    dispatch = {
        "init": cmd_init, "sync": cmd_sync, "serve": cmd_serve, "task": cmd_task,
        "backup": cmd_backup, "verify": cmd_verify, "profile": cmd_profile,
        "zones": cmd_zones, "anchors": cmd_anchors,
        "prompt": cmd_prompt, "notify": cmd_notify, "tool": cmd_tool,
        "onboarding": cmd_onboarding,
        "health": cmd_health, "subjective": cmd_subjective, "labels": cmd_labels,
        "today": cmd_today,
    }
    dispatch[args.cmd](cfg, args)

if __name__ == "__main__":
    main()
