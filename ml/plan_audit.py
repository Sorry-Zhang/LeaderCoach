from __future__ import annotations

import argparse
import json
from datetime import date

from core import db as dbmod
from core.adapt import adapt_week
from core.config import load_config
from core import daily as dailymod
from core.daily import compute_engine_daily
from core.templates import (budget_formula, build_week, ensure_quality_sessions,
                              rebalance_intensity, select_template)
from ml.anchor_profile import run as profile_run

def _flags(conn, day: str) -> dict:
    rs = conn.execute("SELECT value FROM meta WHERE key='red_s_state'").fetchone()
    inj = conn.execute(
        "SELECT COUNT(*) c FROM injury_history WHERE status IN ('active','restricted')"
    ).fetchone()
    return {"red_s_active": bool(rs and rs["value"] == "active"),
            "injury_active": bool(inj and inj["c"] > 0)}

def _forecast_items(engine: dict) -> list:
    """取训练预测项。新字段为空列表时不能退回旧字段（旧字段是 JSON 字符串会误解）。"""
    v = engine.get("training_forecast")
    if v is None:
        v = engine.get("gates_triggered") or []
        if isinstance(v, str):
            import json
            try:
                v = json.loads(v)
            except ValueError:
                v = []
    return v if isinstance(v, list) else []


def _cap_session_load(week: dict, basis: dict) -> list[str]:
    """把单节课负荷压到「观测单次中位数 × 1.6」以内，时长按 AU/RPE 反解。

    只在预算基准来自观测值时启用：稳定期的 CTL 预算已经隐含了单次负荷水平，
    而观测基准是「他最近在做多少」，单次上限才需要用数据兜住。
    """
    from core.templates import resync_from_au

    if basis.get("basis") not in ("observed_warmup", "observed_gap"):
        return []
    median = (basis.get("observed") or {}).get("median_session_au")
    if not median:
        return []
    limit = int(round(median * 1.6))
    capped = []
    for day, d in week["days"].items():
        for s in d.get("sessions") or []:
            au = s.get("planned_au") or 0
            if au > limit and s.get("planned_rpe"):
                s["planned_au"] = limit
                resync_from_au(s)
                capped.append(f"{day}:{s.get('slot')} {int(au)}→{limit} AU")
    return capped


def build_plan(conn, cfg, day: str, focus: str | None = None) -> dict:
    # 冷启动门控放在这里而不是各调用方：任何生成课表的路径都绕不过去。
    from core import onboarding
    onboarding.require_planning(conn, cfg, day)
    ed = compute_engine_daily(conn, cfg, day)
    fl = _flags(conn, day)
    acwr = ed.get("acwr")
    state = {
        "red_s_active": fl["red_s_active"],
        "injury_active": fl["injury_active"],
        "days_to_race": None,
        "tsb": ed.get("tsb"),
        "acwr": acwr,
        "block_week": 0,
        "completion_pct": None,
        "acwr_band": "green" if (acwr is not None and 0.8 <= acwr <= 1.3) else "other",
        "forecast_history": _forecast_items(ed),
    }
    sport_hist = {r["sport_id"]: r["c"] for r in conn.execute(
        "SELECT sport_id, COUNT(*) c FROM activities WHERE source=? GROUP BY sport_id",
        (dbmod.active_source(cfg),))}
    registry = [dict(r) for r in conn.execute(
        "SELECT sport_id, display_name, family, role, pattern, priority, active "
        "FROM sport_registry WHERE active=1 ORDER BY priority, sport_id").fetchall()]
    sel = select_template(state, cfg)
    budget, basis = dailymod.week_budget(conn, cfg, day, ed["ctl"],
                                        ed.get("flags") or [])
    # registry 传进去：模板里的运动组合是作者的，用户没声明的槽位必须丢掉
    week = build_week(sel["template_id"], budget, cfg, t4_level=sel.get("t4_level"),
                      registry=registry)
    # **顺序很重要**：先补足质量课，再适配。
    # 反过来的话，adapt_week 会看到「两次轻松跑」而把其中一次换成骑行
    # （次要项目补位），随后 ensure_quality 又把周六的轻松跑升成质量课，
    # 结果是一周里真正的 run 轻松跑变成 0 次 —— 而 easy 跑量恰恰是最缺的那块。
    try:
        week = ensure_quality_sessions(week, int(cfg["templates"].get("quality_per_week", 1)), cfg)
    except Exception:  # noqa: BLE001
        pass
    week = adapt_week(week, sport_hist, focus=focus, week_index=0)
    # 观测基准下的单节上限：一节课不该是平时单次负荷的 1.6 倍以上
    # （新手 CTL 低时，模板的质量课会按比例放大成他不曾做过的大课）
    capped = _cap_session_load(week, basis)
    if capped:
        week.setdefault("au_trace", {})["session_cap_applied"] = capped
    # 强度分布：把高强度课压到下限，把预算余量换成轻松时长（R7 的同一条规则）
    endurance = [r["sport_id"] for r in registry if r.get("family") == "run_family"] or ["run"]
    intensity = rebalance_intensity(week["days"], week.get("week_budget_au") or budget,
                                    cfg, endurance_sports=endurance)
    if intensity.get("moved_min") or intensity.get("trimmed"):
        tr = week.setdefault("au_trace", {})
        tr["intensity_rebalance"] = intensity
        # 调节会改时长（进而改负荷），总量与超预算标记必须重算，
        # 否则 today 显示的还是调节前的数
        tr["planned_au_total_before_rebalance"] = tr.get("planned_au_total")
        total = sum((s.get("planned_au") or 0)
                    for d in week["days"].values() for s in d.get("sessions") or [])
        tr["planned_au_total"] = total
        target = week.get("week_budget_au") or budget
        tr["over_budget"] = bool(target) and total > target * 1.05
    # 补上配速处方：没有锚点时 annotate_plan 会显式标注「未设锚点」，
    # 而不是编一个配速出来（见 docs/hypotheses.md H-010）
    try:
        from core import paces as pacesmod
        pp = pacesmod.plan_paces(conn)
        week["days"] = pacesmod.annotate_plan(week["days"], pp)
        week["pace_anchor"] = (pp or {}).get("_info")
    except Exception:  # noqa: BLE001
        week["pace_anchor"] = None
    return {"day": day, "engine": ed, "state": state, "selection": sel,
            "budget": budget, "budget_basis": basis,
            "week": week, "sport_hist": sport_hist}

def audit(plan: dict, diagnosis: dict) -> dict:
    week = plan["week"]
    sessions = [s for d in week["days"].values() for s in d["sessions"]]
    total_au = sum(s.get("planned_au") or 0 for s in sessions)
    high_au = sum(s.get("planned_au") or 0 for s in sessions
                  if (s.get("planned_rpe") or 0) >= 7)
    quality = [s for s in sessions
               if s.get("slot") in ("primary_quality", "primary_quality_2")]
    long_run = [s for s in sessions if s.get("slot") == "primary_long"]
    structures = [s.get("structure") for s in sessions if s.get("structure")]
    has_endurance = any(x in ("threshold", "tempo") for x in structures)

    checks = []
    ctl = plan["engine"]["ctl"]
    basis = plan.get("budget_basis") or {"basis": "ctl", "ctl_au": round(7 * ctl)}
    target = basis.get("ctl_au") if basis["basis"] == "ctl" else plan.get("budget")
    label = ("周预算 vs 7×CTL" if basis["basis"] == "ctl"
             else "周预算 vs 观测周量（warmup）")
    checks.append({
        "check": label,
        "value": f"{week['week_budget_au']} / {target}",
        "pass": abs(week["week_budget_au"] - target) <= max(30, 0.1 * target),
    })
    checks.append({"check": "质量课数量 ≤2", "value": len(quality),
                   "pass": len(quality) <= 2})
    hi_share = round(high_au / total_au * 100, 1) if total_au else 0
    checks.append({"check": "高强度占比 ≤20%", "value": f"{hi_share}%",
                   "pass": hi_share <= 20})
    checks.append({"check": "长距离 ≤30% 周量",
                   "value": f"{round((long_run[0]['planned_au'] / total_au * 100), 1)}%"
                   if long_run and total_au else "无长距离",
                   "pass": bool(long_run) and total_au and
                           long_run[0]["planned_au"] / total_au <= 0.30})

    focus = diagnosis.get("focus")
    if focus == "endurance":
        checks.append({
            "check": "诊断=耐力短板 → 计划含阈值/节奏课",
            "value": "有" if has_endurance else "无（只有 intervals）",
            "pass": has_endurance,
            "note": "T1 的周二质量课是 intervals，不是 threshold/tempo",
        })
    elif focus == "speed":
        checks.append({"check": "诊断=速度短板 → 计划含间歇课",
                       "value": "有" if "intervals" in structures else "无",
                       "pass": "intervals" in structures})

    plan_sports = {s.get("sport_id") for s in sessions if s.get("sport_id")}
    hist = plan.get("sport_hist") or {}
    cls = week.get("sport_classes") or {}
    never_done = sorted(s for s in plan_sports
                        if s not in hist and cls.get(s) != "occasional")
    not_planned = sorted(set(hist) - plan_sports)
    checks.append({
        "check": "计划项目与实际运动构成一致",
        "value": f"计划={sorted(plan_sports)} 历史={sorted(hist)}",
        "pass": not never_done,
        "note": (f"计划包含从未做过的项目：{never_done}。" if never_done else "")
                + (f"历史有但计划未含：{not_planned}。" if not_planned else ""),
    })

    # 只有 enforce 级预测项才算「命中」；observe/info（如 G11 观察项）不阻塞计划
    gates_all = _forecast_items(plan["engine"])
    gates = [g for g in gates_all
             if str(g.get("severity") or "enforce").lower() == "enforce"]
    checks.append({"check": "预测项未命中", "value": len(gates), "pass": not gates,
                   "gates": gates,
                   "observed": [g for g in gates_all if g not in gates]})

    failed = [c["check"] for c in checks if not c["pass"]]
    return {
        "template": week["template_id"],
        "week_budget_au": week["week_budget_au"],
        "sessions": len(sessions),
        "quality_sessions": len(quality),
        "structures": structures,
        "high_intensity_share_pct": hi_share,
        "checks": checks,
        "failed": failed,
        "verdict": "计划与诊断/训练预测一致" if not failed else "存在不一致：" + "；".join(failed),
    }

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=date.today().isoformat())
    args = p.parse_args(argv)
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        from core.onboarding import OnboardingRequired
        try:
            prof = profile_run(conn)
            plan = build_plan(conn, cfg, args.date, focus=prof.get("diagnosis", {}).get("focus"))
        except OnboardingRequired as e:
            print(json.dumps(e.payload, ensure_ascii=False, indent=2))
            raise SystemExit(2)
    finally:
        conn.close()
    report = {
        "date": args.date,
        "diagnosis": prof.get("diagnosis"),
        "engine_state": {k: plan["engine"].get(k) for k in
                         ("ctl", "atl", "tsb", "acwr", "readiness_score", "flags")},
        "selection": plan["selection"],
        "audit": audit(plan, prof.get("diagnosis") or {}),
        "week": plan["week"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))

if __name__ == "__main__":
    main()
