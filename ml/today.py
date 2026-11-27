from __future__ import annotations

import argparse
import json
from datetime import date

from core import db as dbmod
from core.config import load_config
from ml.anchor_profile import run as profile_run
from ml.plan_audit import build_plan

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
            s["notes"] = (s.get("notes") or "") + " 预测降级：质量课→轻松"
            actions.append(f"{s.get('sport_id')} 质量课→轻松")
        elif ids & DOWN_GATES and (s.get("planned_rpe") or 0) >= 7:
            s["planned_rpe"] = max(3, (s.get("planned_rpe") or 7) - 1)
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
    prof = profile_run(conn)
    focus = (prof.get("diagnosis") or {}).get("focus")
    plan = build_plan(conn, cfg, day, focus=focus)
    wd = date.fromisoformat(day).strftime("%a").lower()[:3]
    sessions = list(plan["week"]["days"].get(wd, {}).get("sessions") or [])
    gates = _forecast_items(plan["engine"])
    adjusted, actions = apply_gates(sessions, gates)

    ed = plan["engine"]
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
        "配速锚点": plan["week"].get("pace_anchor"),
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
