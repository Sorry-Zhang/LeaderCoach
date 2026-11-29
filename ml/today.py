from __future__ import annotations

import argparse
import json
from datetime import date

from core import db as dbmod
from core.config import load_config
from ml.anchor_profile import run as profile_run
from ml.plan_audit import build_plan
from core.templates import resync_from_minutes

WD = {"mon": "周一", "tue": "周二", "wed": "周三", "thu": "周四",
      "fri": "周五", "sat": "周六", "sun": "周日"}

REST_GATES = {"G2", "G5"}
# G11：主观强度残差偏高（默认 observe，只有 severity=enforce 时才真降级）
EASY_GATES = {"G1", "G3", "G7", "G8", "G10", "G11"}
DOWN_GATES = {"G4", "G9"}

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


def apply_gates(sessions: list[dict], gates: list[dict]) -> tuple[list[dict], list[str]]:
    """按训练预测项调整当天课表。

    只有 `severity` 为 enforce（或缺省）的项才真正改计划；
    `observe` / `info` 只提示不改（G11 默认就是 observe）。
    """
    ids = {g["gate"] for g in gates
           if str(g.get("severity") or "enforce").lower() == "enforce"}
    actions = []
    out = []
    if ids & REST_GATES:
        actions.append("触发休息预测 → 今日休息")
        return [], actions

    for s in sessions:
        s = dict(s)
        if ids & EASY_GATES and (s.get("planned_rpe") or 0) >= 6:
            s["planned_rpe"] = 3
            s["structure"] = None
            # 降级后负荷跟着降（AU = RPE × 时长），不是只改个标签
            resync_from_minutes(s)
            s["notes"] = (s.get("notes") or "") + " 预测降级：质量课→轻松"
            actions.append(f"{s.get('sport_id')} 质量课→轻松")
        elif ids & DOWN_GATES and (s.get("planned_rpe") or 0) >= 7:
            s["planned_rpe"] = max(3, (s.get("planned_rpe") or 7) - 1)
            resync_from_minutes(s)
            actions.append(f"{s.get('sport_id')} 强度降一档")
        out.append(s)
    return out, actions

def _fmt_session(s: dict) -> dict:
    out = {
        "项目": s.get("sport_id"),
        "类型": s.get("slot"),
        "时长_min": s.get("planned_min"),
        "RPE": s.get("planned_rpe"),
        "AU": s.get("planned_au"),
        "结构": s.get("structure"),
        "说明": s.get("notes") or "",
    }
    # 配速处方（H-010）：没有锚点时显示「未设锚点」，不编配速
    if s.get("sport_id") == "run":
        out["强度区"] = s.get("pace_zone")
        out["处方"] = s.get("workout")
    return out

def today(conn, cfg, day: str) -> dict:
    # 冷启动门控：档案不全 / 无基线时**不排课**。
    # 以前这里会输出模板常量（run 110 min）与单支柱准备度（75.0），
    # 两个数字都不是这个人的。拒绝给数字比给假数字安全。
    from core import onboarding
    gate = onboarding.planning_gate(conn, cfg, day)
    wd = date.fromisoformat(day).strftime("%a").lower()[:3]
    if gate is not None:
        return {
            "日期": day, "星期": WD.get(wd, wd),
            "error": gate["error"], "message": gate["message"],
            "onboarding": gate["onboarding"],
            "状态": {"CTL": None, "ATL": None, "TSB": None,
                       "ACWR": None, "Readiness": None},
            "诊断": None, "模板": None, "训练预测": [], "调整": [],
            "今日安排": [], "周预算_AU": None, "配速锚点": None,
        }

    prof = profile_run(conn)
    focus = (prof.get("diagnosis") or {}).get("focus")
    plan = build_plan(conn, cfg, day, focus=focus)
    sessions = list(plan["week"]["days"].get(wd, {}).get("sessions") or [])
    gates = _forecast_items(plan["engine"])
    adjusted, actions = apply_gates(sessions, gates)

    ed = plan["engine"]
    trace = plan["week"].get("au_trace") or {}
    basis = plan.get("budget_basis") or {}
    warnings = []
    if basis.get("basis") in ("observed_warmup", "observed_gap"):
        warnings.append(f"预算基准={basis.get('basis')}（{basis.get('note')}）")
    if trace.get("over_budget"):
        warnings.append(
            f"周课量 {trace.get('planned_au_total')} AU 超出 CTL 预算 {trace.get('budget_au')} AU："
            "已压到单次课下限，剩下的超量只能靠多几天数据修正（warmup 期间只作方向）")
    if trace.get("dropped"):
        warnings.append("为适配预算降课：" + "、".join(trace["dropped"]))
    intensity = trace.get("intensity_rebalance") or {}
    if intensity.get("target") and not intensity.get("met", True):
        warnings.append(
            f"耐力课低强度时间占比 {round((intensity.get('after_share') or 0)*100)}% "
            f"仍未达 {round(intensity['target']*100)}% 目标：已把高强度课压到下限、"
            "轻松课加到单节上限，再调就要动周预算或课数")
    return {
        "日期": day,
        "星期": WD.get(wd, wd),
        "状态": {
            "CTL": ed.get("ctl"), "ATL": ed.get("atl"), "TSB": ed.get("tsb"),
            "ACWR": ed.get("acwr"), "Readiness": ed.get("readiness_score"),
        },
        "诊断": focus,
        "模板": plan["selection"].get("template_id"),
        "训练预测": [g.get("gate") for g in gates],
        "调整": actions,
        "今日安排": [_fmt_session(s) for s in adjusted] or [{"说明": "休息日"}],
        "周预算_AU": plan["week"].get("week_budget_au"),
        "预算基准": basis.get("basis"),
        "周课量_AU": trace.get("planned_au_total"),
        "计划告警": warnings,
        "配速锚点": plan["week"].get("pace_anchor"),
        "onboarding": onboarding.status(conn, cfg, day),
    }

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=date.today().isoformat())
    args = p.parse_args(argv)
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        report = today(conn, cfg, args.date)
    finally:
        conn.close()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))

if __name__ == "__main__":
    main()
