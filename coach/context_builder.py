from __future__ import annotations

import json
from pathlib import Path

def capability_matrix(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM sport_registry WHERE active=1 ORDER BY priority").fetchall()
    out = []
    for r in rows:
        out.append({
            "sport_id": r["sport_id"],
            "display_name": r["display_name"],
            "role": r["role"],
            "family": r["family"],
            "load_path": r["load_path"],
            "pattern": r["pattern"],
            "mesocycle": r["mesocycle_state"],
            "floor_sessions": r["maintenance_floor_sessions"],
            "goal": r["goal_text"],
            "goal_date": r["goal_date"],
        })
    return out

ROLE_LABEL = {"primary": "主项", "secondary": "次项", "support": "支撑", "fixed": "固定项"}
ROLE_ORDER = ("primary", "secondary", "support", "fixed")


def sport_roles(conn) -> str:
    """提示词首行的项目描述，从 sport_registry 渲染，不写死任何人的组合。"""
    try:
        rows = conn.execute(
            "SELECT sport_id, display_name, role FROM sport_registry "
            "WHERE active=1 ORDER BY priority, sport_id").fetchall()
    except Exception:  # noqa: BLE001
        rows = []
    if not rows:
        return "尚未声明运动组合（先 save_sport_registry）"
    buckets: dict[str, list[str]] = {}
    for r in rows:
        role = r["role"]
        # other 是未分类活动的收容项目，不是用户声明的运动，不进角色描述
        if role is None or r["sport_id"] == "other":
            continue
        buckets.setdefault(role, []).append(r["display_name"] or r["sport_id"])
    if not buckets:
        return "已声明项目未设角色（role），请在 save_sport_registry 里补 primary/secondary/support/fixed"
    parts = []
    for role in ROLE_ORDER + tuple(k for k in buckets if k not in ROLE_ORDER):
        if role in buckets:
            label = ROLE_LABEL.get(role, role)
            parts.append(f"{label}：{'、'.join(buckets[role])}")
    return "；".join(parts)


def athlete_profile(conn) -> dict:
    r = conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone()
    if not r:
        return {}
    return {k: r[k] for k in r.keys() if k != "id"}

def forecast_table(cfg: dict) -> str:
    """训练预测项清单：条件与动作都从配置读，避免文档和引擎各说一套。"""
    f = cfg["fitness"]
    t = cfg["training_forecast"]
    s_cfg = cfg.get("sleep") or {}
    rows = [
        ("G1", f"TSB ≤ {f['tsb_soft_gate']}", "当日只安排轻松课"),
        ("G2", f"TSB ≤ {f['tsb_hard_gate']}", "休息日"),
        ("G3", f"ACWR > {cfg['acwr']['freeze_threshold']}", "质量课冻结（当日+次日）"),
        ("G4", f"HRV 偏离 ≤ {t['hrv_dev_threshold']}% 连续 {t['hrv_persist_days']} 天", "强度降级一档"),
        ("G4b", f"HRV 单日骤降 ≤ {t['hrv_single_drop_down']}%", "建议降级（用户选择）"),
        ("G4c", f"HRV 单日骤降 ≤ {t['hrv_single_drop_easy']}%", "建议轻松课（用户选择）"),
        ("G5", f"静息心率偏离 ≥ +{t['rhr_dev_threshold']}% 连续 {t['rhr_persist_days']} 天 或发热",
         "疾病方案（休息）"),
        ("G6", "伤病旗/active 约束", "禁跑 + 按伤位限制"),
        ("G7", f"准备度 < {t['readiness_easy_floor']}", "默认轻松日"),
        ("G8", f"睡眠状态分 < min(个人 p10, {s_cfg.get('g8_absolute_floor', 60)})"
               f"（当前 {s_cfg.get('g8_mode', 'observe')}）",
         "enforce 时当日不排质量课；observe 只记录"),
        ("G9", "RED-S active", "负荷 −20~30% + 蛋白质 1.8–2.2 g/kg"),
        ("G10", "痛经 cramps ≥7/10", "当日只安排轻松课"),
    ]
    lines = ["| 预测项 | 条件 | 动作 |", "|---|---|---|"]
    for g, c, a in rows:
        lines.append(f"| {g} | {c} | {a} |")
    return "\n".join(lines)


def interference_matrix() -> str:
    return """- 下肢大重量（squat/hinge，RPE≥7）→ 跑步质量课：间隔 24h
- 长距离 ≥90min（run 族）→ 下肢力量：间隔 24h
- 指力板（hang）↔ 攀岩：间隔 48h（双向）
- 高强度攀岩 → 上肢拉（pull/push）：间隔 24–48h
- 同日轻松跑 + 力量：力量在后，间隔 ≥6h
- 同日攀强度 + 跑：攀在前（落地缓冲，安全顺序）
- 减脂模式激活：上述间隔 ×1.5
- 同日双课 RPE 之和 ≥15 → 次日不排质量课"""

def weekly_constraints() -> str:
    return """- 校验器 R1–R17 三档判定（REJECT 拒绝 / WARN 告警 / PASS），证据标签随行。
- 周预算 = 7 × CTL × 模板 modifier，上限 ≤ 7×CTL×1.08。
- 每周 ≥1 个零负荷日（day_type=rest_zero）。
- 质量课 ≤3/周（减脂 ≤2）；低强度占比 ≥75%。
- 完成率口径：预测豁免后口径（撤课不入分母）。"""

def build_system_prompt(cfg: dict, conn) -> str:
    """把模板、档案、门禁与**锚点校准等级**合成系统提示词。

    校准等级必须出现在提示词里：不写清楚「LTHR 是估计值」「VDOT 只是下界」，
    模型就会把分区/配速当成已验算的个人参数，给出过硬的处方。
    """
    from core import calibration
    from core import onboarding as onboardingmod
    tpl = (Path(cfg["_root"]) / "coach" / "system_prompt.md.j2").read_text(encoding="utf-8")
    ap = athlete_profile(conn)
    cm = capability_matrix(conn)
    return (tpl
            .replace("{{ENGINE_VERSION}}", "1.8")
            .replace("{{SCHEMA_VERSION}}", "1.7")
            .replace("{{PARAM_VERSION}}", "p2026-10")
            .replace("{{SPORT_ROLES}}", sport_roles(conn))
            .replace("{{ATHLETE_PROFILE_JSON}}", json.dumps(ap, ensure_ascii=False, indent=2))
            .replace("{{ONBOARDING_STATE}}", json.dumps(
                onboardingmod.status(conn, cfg), ensure_ascii=False, indent=2))
            .replace("{{CAPABILITY_MATRIX_JSON}}", json.dumps(cm, ensure_ascii=False, indent=2))
            .replace("{{GATES_TABLE}}", forecast_table(cfg))
            .replace("{{INTERFERENCE_MATRIX}}", interference_matrix())
            .replace("{{WEEKLY_CONSTRAINTS}}", weekly_constraints())
            + "\n\n# 17 锚点校准等级（每轮必读）\n"
            + "以下两个锚点决定了所有心率区与训练配速。等级 T0/T1 时它们是**估计值**，\n"
            + "不是实测值：可以给区间与方向，不可声称精确，不可据此下硬性结论。\n"
            + calibration.render(conn, cfg, compact=True) + "\n")
