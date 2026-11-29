"""冷启动门控（onboarding gate）。

为什么需要这个模块
------------------
空库 `init` 之后，`today` 曾经照样输出 `run 110 min / RPE 4 / Readiness 75.0`：
时长来自 `templates/T1_base.json` 的常量，准备度来自「只有一个 TSB 支柱」的插值
（TSB=0 → 75 分）。两个数字都不是这个人的，是模板与插值的副产品。

排课有两个不可省略的前提：

1. **人**：档案里有性别、HRmax、HRrest、睡眠需要量——没有它们，五区、准备度、
   RED-S/周期分支都无从计算；
2. **基线**：至少若干天带负荷的训练记录——没有它们 CTL=0，周预算 = 7×0 = 0 AU，
   而模板里的时长照旧是 110 min，等于把时长和负荷拆成两套互不相干的数字。

缺任何一条，正确行为都不是"给一份保守的课表"，而是**说清楚缺什么、怎么补**。
门控只判断"能不能排"，不做任何替代性推测。

用法
----
    from core import onboarding
    st = onboarding.status(conn, cfg)          # 状态 + 缺失项 + 下一步
    gate = onboarding.planning_gate(conn, cfg) # 不能排课时返回 E_ONBOARDING_REQUIRED
"""

from __future__ import annotations

import sqlite3

from . import db as dbmod

# 引擎真正需要的档案字段（缺一项就出不了可信排课）。
# 注意：birth_age / height / goal_text / calendar_grid 是「更准」的字段，不是「能算」的前提，
# 因此不进 required——否则已有开发库（birth_year/height 为 NULL）也会被锁死。
PROFILE_FIELDS = (
    ("sex", "性别", "周期与 RED-S 分支、睡眠与准备度口径"),
    ("hr_max", "最大心率 HRmax", "心率五区上限、HRV/RHR 偏移口径"),
    ("hr_rest", "静息心率 HRrest", "负荷换算与准备度"),
    ("sleep_need_h", "睡眠需要量 h", "睡眠状态分（SSHI）的中心值"),
)

# 数据可信基线（warmup 口径沿用引擎的 28 天）
TRUST_BASELINE_DAYS = 28
DEFAULT_MIN_BASELINE_DAYS = 7

# 建档问话（一次问一组，答案直接落库）
NEXT_QUESTION = {
    "sex": "你的生理性别是 male 还是 female？（周期与 RED-S 判定要用）",
    "hr_max": "你知道自己的最大心率吗？不知道的话，用最近半年的最高心率或 220−年龄 给个估计值，我会标成估计值。",
    "hr_rest": "早上刚醒、还没起身时量的静息心率是多少？",
    "sleep_need_h": "你睡几个小时算睡够？给个整数或 0.5 的小时（默认 7.5）。",
}
SPORTS_QUESTION = ("你练哪些项目？每个项目告诉我：名称、角色（主项/次项/支撑/固定）、"
                   "每周几次、有没有目标。例：跑步 主项 每周 4–5 次，目标半马 1:30。")

STATE_LABEL = {
    "new": "档案未建立",
    "profile_done": "档案已建立，缺训练数据",
    "data_linked": "有数据，基线不足 28 天",
    "ready": "可排课",
}

VALID_SEX = ("male", "female")
VALID_CONTRA = ("none", "hormonal", "hormonal_continuous", "nonhormonal")
VALID_FAMILY = ("run_family", "climb_family", "strength", "skill_fixed", "unclassified")
VALID_ROLE = ("primary", "secondary", "support", "fixed")
VALID_LOAD_PATH = ("srpe", "srpe+hr_cross", "srpe+power")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _cfg_val(cfg: dict | None, dotted: str, default):
    node = cfg or {}
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _profile(conn):
    try:
        return conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone()
    except sqlite3.OperationalError:
        return None


def _missing(prof) -> list[dict]:
    """缺失的档案字段。LTHR 不单独列：有 HRmax 就能估计 LTHR，
    两者全无时 HRmax 已经在列表里，重复列一项只会让提示变长。"""
    out = []
    for key, label, why in PROFILE_FIELDS:
        value = prof[key] if prof is not None else None
        if value is None or (isinstance(value, str) and not value.strip()):
            out.append({"field": key, "label": label, "why": why, "how": "python main.py profile init"})
    return out


def _baseline(conn, cfg) -> dict:
    """基线只看「有负荷的训练日」，不看空同步：设备同步了睡眠但没有课，仍算无基线。"""
    src = dbmod.active_source(cfg)
    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT substr(start_time,1,10)) AS days, "
            "       MIN(substr(start_time,1,10)) AS first_day, "
            "       MAX(substr(start_time,1,10)) AS last_day "
            "FROM activities WHERE source=? AND COALESCE(load_final,0) > 0", (src,)
        ).fetchone()
    except sqlite3.OperationalError:
        return {"days": 0, "first_day": None, "last_day": None, "source": src}
    days = (row["days"] or 0) if row else 0
    return {"days": days,
            "first_day": row["first_day"] if row else None,
            "last_day": row["last_day"] if row else None,
            "source": src}


def calendar(conn) -> dict:
    """读 athlete_profile.calendar_grid（每周可用时段）。给 R14 校验用。

    返回 {"windows": [...], "timezone": str}；没有或读不出来时返回空 dict，
    校验器据此跳过 R14（没填时段不等于没时间，不能凭空报警）。
    """
    import json as _json
    prof = _profile(conn)
    if prof is None or not prof["calendar_grid"]:
        return {}
    try:
        grid = _json.loads(prof["calendar_grid"])
    except ValueError:
        return {}
    if not isinstance(grid, dict):
        return {}
    return grid


def _sports(conn) -> dict:
    """运动组合是否已由用户确认。

    `db/seed.sql` 里的 run/climb/table_tennis/strength 是开发者的组合，不是默认值。
    仅当 meta.sport_registry_declared='1' 且至少一个 active 项目时才认为「用户说过自己练什么」。
    """
    try:
        rows = conn.execute(
            "SELECT sport_id FROM sport_registry WHERE active=1").fetchall()
        flag = conn.execute(
            "SELECT value FROM meta WHERE key='sport_registry_declared'").fetchone()
    except sqlite3.OperationalError:
        return {"declared": False, "active": [], "count": 0}
    active = [r["sport_id"] for r in rows]
    return {"declared": bool(flag and str(flag["value"]) == "1"),
            "active": active, "count": len(active)}


def status(conn, cfg: dict | None = None, day: str | None = None) -> dict:
    """当前冷启动状态。纯只读，不写库、不触发引擎计算。"""
    prof = _profile(conn)
    missing = _missing(prof)
    base = _baseline(conn, cfg)
    sports = _sports(conn)
    min_days = int(_cfg_val(cfg, "onboarding.min_baseline_days", DEFAULT_MIN_BASELINE_DAYS))

    profile_ok = not missing
    sports_ok = sports["declared"] and sports["count"] > 0
    has_baseline = base["days"] >= min_days

    if not profile_ok:
        state = "new"
    elif not sports_ok or not has_baseline:
        state = "profile_done"
    elif base["days"] < TRUST_BASELINE_DAYS:
        state = "data_linked"
    else:
        state = "ready"

    reasons = []
    if not profile_ok:
        reasons.append("profile_incomplete")
    if not sports_ok:
        reasons.append("sports_not_declared")
    if not has_baseline:
        reasons.append("no_baseline")

    next_q = None
    if missing:
        next_q = NEXT_QUESTION.get(missing[0]["field"])
    elif not sports_ok:
        next_q = SPORTS_QUESTION

    return {
        "state": state,
        "label": STATE_LABEL[state],
        "can_plan": profile_ok and sports_ok and has_baseline,
        "blocked_reasons": reasons,
        "missing_fields": missing,
        "next_question": next_q,
        "sports": sports,
        "baseline": {
            "load_days": base["days"],
            "required_days": min_days,
            "first_day": base["first_day"],
            "last_day": base["last_day"],
            "source": base["source"],
            "days_to_trustworthy": max(0, TRUST_BASELINE_DAYS - base["days"]),
        },
        "next_action": _next_action(profile_ok, sports_ok, has_baseline, min_days),
    }


def _next_action(profile_ok: bool, sports_ok: bool, has_baseline: bool, min_days: int) -> str:
    if not profile_ok:
        return ("在对话里告诉我缺失的字段（我会用 save_athlete_profile 写入），"
                "或运行 `python main.py profile init`。")
    if not sports_ok:
        return "告诉我你练哪些项目、各自什么角色，我用 save_sport_registry 写入。"
    if not has_baseline:
        return ("先同步设备数据（sync_garmin / python main.py sync），"
                f"或手动补录已有训练；至少需要 {min_days} 个带负荷的训练日。")
    return "可以排课。基线不足 28 天时按 warmup 处理：数字只作方向，不作结论。"


def _message(st: dict) -> str:
    parts = ["E_ONBOARDING_REQUIRED：档案/基线不足，拒绝产出训练安排。"]
    if "profile_incomplete" in st["blocked_reasons"]:
        parts.append("缺少：" + "、".join(m["label"] for m in st["missing_fields"]) + "。")
    if "sports_not_declared" in st["blocked_reasons"]:
        parts.append("运动组合还没确认（现在是种子默认值，不是你的组合）。")
    if "no_baseline" in st["blocked_reasons"]:
        parts.append(f"带负荷训练日 {st['baseline']['load_days']} 天"
                     f"（< {st['baseline']['required_days']} 天），CTL 与周预算无基线。")
    parts.append(st["next_action"])
    return "".join(parts)


def planning_gate(conn, cfg: dict | None = None, day: str | None = None) -> dict | None:
    """能排课返回 None；不能排课返回可直接回给调用方的结构化错误。"""
    st = status(conn, cfg, day)
    if st["can_plan"]:
        return None
    return {"error": "E_ONBOARDING_REQUIRED", "message": _message(st), "onboarding": st}


class OnboardingRequired(RuntimeError):
    """档案/基线不足时，任何生成课表的路径都必须抬这个异常，不能返回模板。"""

    def __init__(self, payload: dict):
        super().__init__(payload["message"])
        self.payload = payload


def require_planning(conn, cfg: dict | None = None, day: str | None = None) -> None:
    """排课前的强制检查（放在 `build_plan` 等入口，避免新调用方绕过门控）。"""
    gate = planning_gate(conn, cfg, day)
    if gate is not None:
        raise OnboardingRequired(gate)

# ═══════════════════════════════════════════════════════════
# 写入：对话式建档案（MCP save_* 工具的下层实现，CLI 也可复用）
#
# 原则：
# - 部分更新（None = 不改），不因一次只说了一项就把其他字段清空；
# - 每个值都要过范围/枚举校验，宁可报错也不写进去一个「大概对」的数字；
# - 写档案后重算五区（hr_zones.apply），但不重算历史活动（recompute=False）。
# ═══════════════════════════════════════════════════════════

def _now() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _check_int(v, field: str, lo: int, hi: int) -> int:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{field} 需要整数，收到 {v!r}")
    if not lo <= iv <= hi:
        raise ValueError(f"{field} 超出合理范围 {lo}–{hi}：{iv}")
    return iv


def _check_float(v, field: str, lo: float, hi: float) -> float:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{field} 需要数字，收到 {v!r}")
    if not lo <= fv <= hi:
        raise ValueError(f"{field} 超出合理范围 {lo}–{hi}：{fv}")
    return fv


def _check_date(v, field: str) -> str:
    from datetime import date as _date
    try:
        return _date.fromisoformat(str(v)[:10]).isoformat()
    except ValueError:
        raise ValueError(f"{field} 需要 YYYY-MM-DD，收到 {v!r}")


def _ensure_row(conn) -> None:
    conn.execute(
        "INSERT INTO athlete_profile(id, sex, hr_zones, updated_at) VALUES(1, '', '{}', ?) "
        "ON CONFLICT(id) DO NOTHING", (_now(),))


def save_profile(conn, cfg: dict | None = None, *, sex=None, birth_year=None,
                 height_cm=None, hr_max=None, hr_max_source=None, hr_rest=None,
                 hr_rest_source=None, sleep_need_h=None, lthr=None, lthr_source=None,
                 contraception=None, goal_text=None, race_date=None) -> dict:
    """写 athlete_profile（部分更新）。返回写入字段与刷新后的 onboarding 状态。"""
    fields: dict[str, object] = {}
    if sex is not None:
        s = str(sex).strip().lower()
        if s not in VALID_SEX:
            raise ValueError(f"sex 只接受 {'/'.join(VALID_SEX)}，收到 {sex!r}")
        fields["sex"] = s
    if birth_year is not None:
        from datetime import date as _date
        fields["birth_year"] = _check_int(birth_year, "birth_year", 1900, _date.today().year)
    if height_cm is not None:
        fields["height_cm"] = _check_float(height_cm, "height_cm", 120, 230)
    if hr_max is not None:
        fields["hr_max"] = _check_int(hr_max, "hr_max", 100, 230)
        fields["hr_max_source"] = hr_max_source or "user_reported"
    if hr_rest is not None:
        fields["hr_rest"] = _check_int(hr_rest, "hr_rest", 30, 110)
        fields["hr_rest_source"] = hr_rest_source or "user_reported"
    if sleep_need_h is not None:
        fields["sleep_need_h"] = _check_float(sleep_need_h, "sleep_need_h", 4, 12)
    if lthr is not None:
        fields["lthr"] = _check_int(lthr, "lthr", 100, 230)
        fields["lthr_source"] = lthr_source or "user_reported"
    if contraception is not None:
        c = str(contraception).strip().lower()
        if c not in VALID_CONTRA:
            raise ValueError(f"contraception 只接受 {'/'.join(VALID_CONTRA)}，收到 {contraception!r}")
        fields["contraception"] = c
    if goal_text is not None:
        fields["goal_text"] = str(goal_text)
    if race_date is not None:
        fields["race_date"] = _check_date(race_date, "race_date")
    if not fields:
        raise ValueError("没有要写入的字段")

    _ensure_row(conn)
    fields["updated_at"] = _now()
    cols = list(fields)
    conn.execute(
        f"UPDATE athlete_profile SET {','.join(f'{c}=?' for c in cols)} WHERE id=1",
        [fields[c] for c in cols])
    conn.commit()

    zones = None
    if "hr_max" in fields or "lthr" in fields:
        from . import hr_zones
        try:
            zones = hr_zones.apply(conn, cfg, lthr=fields.get("lthr"),
                                   model="lthr", source=fields.get("lthr_source"),
                                   recompute=False)
        except ValueError as e:      # 缺锚点时不要把档案写坏，只报告
            zones = {"error": str(e)}
    return {"saved": sorted(k for k in fields if k != "updated_at"),
            "zones": zones,
            "onboarding": status(conn, cfg)}


def save_sport_registry(conn, cfg: dict | None = None, sports: list[dict] | None = None) -> dict:
    """整表替换运动组合。

    没在列表里的项目：有历史活动 → 失活（active=0）而不是删除（活动表有外键）；
    没有历史活动 → 删除。
    """
    if not sports:
        raise ValueError("sports 不能为空：至少要声明一个项目")
    seen = set()
    rows = []
    for s in sports:
        sid = str(s.get("sport_id") or "").strip().lower()
        if not sid:
            raise ValueError("每个项目需要 sport_id（英文小写，如 run / climb）")
        if sid in seen:
            raise ValueError(f"sport_id 重复：{sid}")
        seen.add(sid)
        display = str(s.get("display_name") or sid).strip()
        family = str(s.get("family") or "unclassified").strip()
        if family not in VALID_FAMILY:
            raise ValueError(f"{sid}: family 只接受 {'/'.join(VALID_FAMILY)}")
        role = s.get("role")
        if role is not None and str(role) not in VALID_ROLE:
            raise ValueError(f"{sid}: role 只接受 {'/'.join(VALID_ROLE)}")
        load_path = str(s.get("load_path") or "srpe").strip()
        if load_path not in VALID_LOAD_PATH:
            raise ValueError(f"{sid}: load_path 只接受 {'/'.join(VALID_LOAD_PATH)}")
        pattern = str(s.get("pattern") or "unclassified").strip()
        priority = s.get("priority")
        if priority is not None:
            priority = _check_int(priority, f"{sid}.priority", 1, 3)
        wmin = s.get("weekly_sessions_min")
        wmax = s.get("weekly_sessions_max")
        if wmin is not None:
            wmin = _check_int(wmin, f"{sid}.weekly_sessions_min", 0, 14)
        if wmax is not None:
            wmax = _check_int(wmax, f"{sid}.weekly_sessions_max", 0, 14)
        if wmin is not None and wmax is not None and wmin > wmax:
            raise ValueError(f"{sid}: weekly_sessions_min ({wmin}) > max ({wmax})")
        floor = s.get("maintenance_floor_sessions")
        if floor is not None:
            floor = _check_int(floor, f"{sid}.maintenance_floor_sessions", 0, 14)
        share = s.get("target_load_share")
        if share is not None:
            share = _check_float(share, f"{sid}.target_load_share", 0, 1)
        goal_date = s.get("goal_date")
        if goal_date:
            goal_date = _check_date(goal_date, f"{sid}.goal_date")
        rows.append((sid, display, family, role, load_path, pattern, priority,
                     s.get("goal_text"), goal_date, wmin, wmax, floor, share,
                     str(s.get("mesocycle_state") or "maintenance")))

    deactivated, deleted = [], []
    existing = [r["sport_id"] for r in conn.execute("SELECT sport_id FROM sport_registry")]
    for sid in existing:
        if sid in seen:
            continue
        used = conn.execute(
            "SELECT 1 FROM activities WHERE sport_id=? LIMIT 1", (sid,)).fetchone()
        if used:
            conn.execute("UPDATE sport_registry SET active=0 WHERE sport_id=?", (sid,))
            deactivated.append(sid)
        else:
            conn.execute("DELETE FROM sport_registry WHERE sport_id=?", (sid,))
            deleted.append(sid)

    for (sid, display, family, role, load_path, pattern, priority, goal_text,
         goal_date, wmin, wmax, floor, share, meso) in rows:
        conn.execute(
            "INSERT INTO sport_registry(sport_id, display_name, family, role, load_path, "
            "pattern, priority, goal_text, goal_date, weekly_sessions_min, "
            "weekly_sessions_max, maintenance_floor_sessions, target_load_share, "
            "mesocycle_state, obs_state, active, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,'active',1,?) "
            "ON CONFLICT(sport_id) DO UPDATE SET display_name=excluded.display_name, "
            "family=excluded.family, role=excluded.role, load_path=excluded.load_path, "
            "pattern=excluded.pattern, priority=excluded.priority, "
            "goal_text=excluded.goal_text, goal_date=excluded.goal_date, "
            "weekly_sessions_min=excluded.weekly_sessions_min, "
            "weekly_sessions_max=excluded.weekly_sessions_max, "
            "maintenance_floor_sessions=excluded.maintenance_floor_sessions, "
            "target_load_share=excluded.target_load_share, "
            "mesocycle_state=excluded.mesocycle_state, active=1",
            (sid, display, family, role, load_path, pattern, priority, goal_text,
             goal_date, wmin, wmax, floor, share, meso, _now()))
    conn.execute(
        "INSERT INTO meta(key,value) VALUES('sport_registry_declared','1') "
        "ON CONFLICT(key) DO UPDATE SET value='1'")
    conn.commit()

    share_sum = round(sum(r[12] for r in rows if r[12] is not None), 3)
    warn = []
    if share_sum and not 0.95 <= share_sum <= 1.05:
        warn.append(f"target_load_share 合计 {share_sum}，与 1.0 偏离较大（引擎按占比分配周量）")
    return {"declared": [r[0] for r in rows], "deactivated": deactivated,
            "deleted": deleted, "load_share_sum": share_sum, "warnings": warn,
            "onboarding": status(conn, cfg)}


def save_availability(conn, cfg: dict | None = None, windows: list[dict] | None = None,
                      timezone: str | None = None, note: str | None = None) -> dict:
    """写每周可用时间窗口 → athlete_profile.calendar_grid（R14 槽位校验的唯一输入）。"""
    import json as _json
    from datetime import datetime as _dt
    if not windows:
        raise ValueError("windows 不能为空：至少要给一个可训练时段")
    clean = []
    for w in windows:
        day = str(w.get("day") or "").strip().lower()[:3]
        if day not in WEEKDAYS:
            raise ValueError(f"day 只接受 {'/'.join(WEEKDAYS)}，收到 {w.get('day')!r}")
        try:
            start = _dt.strptime(str(w.get("start")), "%H:%M").strftime("%H:%M")
            end = _dt.strptime(str(w.get("end")), "%H:%M").strftime("%H:%M")
        except ValueError:
            raise ValueError(f"{day}: start/end 需要 HH:MM，收到 {w.get('start')!r}/{w.get('end')!r}")
        if start >= end:
            raise ValueError(f"{day}: start {start} 不早于 end {end}")
        clean.append({"day": day, "start": start, "end": end,
                      "venue": w.get("venue"), "sport_id": w.get("sport_id")})

    prof = _profile(conn)
    grid = {}
    if prof is not None and prof["calendar_grid"]:
        try:
            grid = _json.loads(prof["calendar_grid"])
        except ValueError:
            grid = {}
    if timezone:
        grid["timezone"] = timezone
    if note:
        grid["note"] = note
    grid["windows"] = clean
    if not grid.get("timezone"):
        grid["timezone"] = _dt.now().astimezone().tzname()
    _ensure_row(conn)
    conn.execute("UPDATE athlete_profile SET calendar_grid=?, updated_at=? WHERE id=1",
                 (_json.dumps(grid, ensure_ascii=False), _now()))
    conn.commit()
    return {"windows": clean, "timezone": grid["timezone"],
            "onboarding": status(conn, cfg)}


def set_goal(conn, cfg: dict | None = None, *, sport_id: str, goal_text: str,
             goal_date: str | None = None) -> dict:
    """设目标。主项的目标同时写入 athlete_profile（周期与减量要用）。"""
    sid = str(sport_id or "").strip().lower()
    row = conn.execute("SELECT * FROM sport_registry WHERE sport_id=?", (sid,)).fetchone()
    if row is None:
        raise ValueError(f"没有这个项目：{sid}（先 save_sport_registry 声明）")
    text = str(goal_text or "").strip()
    if not text:
        raise ValueError("goal_text 不能为空")
    gd = _check_date(goal_date, "goal_date") if goal_date else None
    warnings = []
    if gd:
        from datetime import date as _date
        days = (_date.fromisoformat(gd) - _date.today()).days
        if days < 0:
            warnings.append(f"goal_date {gd} 已经过去（{days} 天）")
        elif days < 14:
            warnings.append(f"距目标只有 {days} 天，减量/周期安排的空间很小")

    conn.execute("UPDATE sport_registry SET goal_text=?, goal_date=? WHERE sport_id=?",
                 (text, gd, sid))
    touched_profile = False
    if row["role"] == "primary":
        _ensure_row(conn)
        conn.execute("UPDATE athlete_profile SET goal_text=?, race_date=?, updated_at=? WHERE id=1",
                     (text, gd, _now()))
        touched_profile = True
    conn.commit()
    return {"sport_id": sid, "goal_text": text, "goal_date": gd,
            "updated_profile": touched_profile, "warnings": warnings,
            "onboarding": status(conn, cfg)}


def complete_onboarding(conn, cfg: dict | None = None) -> dict:
    """校验必填项后置 ready。

    只校验「档案 + 运动组合」；训练基线是外部条件，缺了也允许完成建档，
    否则用户永远等不到 sync 就不敢往下走。完成后由 status 报 days_to_trustworthy。
    """
    st = status(conn, cfg)
    if st["missing_fields"]:
        return {"error": "E_MISSING_FIELDS",
                "message": "档案还缺字段：" + "、".join(m["label"] for m in st["missing_fields"]),
                "missing_fields": st["missing_fields"], "onboarding": st}
    if "sports_not_declared" in st["blocked_reasons"]:
        return {"error": "E_NO_SPORTS",
                "message": "还没有确认运动组合（save_sport_registry）",
                "onboarding": st}
    conn.execute(
        "INSERT INTO meta(key,value) VALUES('onboarding_state','ready') "
        "ON CONFLICT(key) DO UPDATE SET value='ready'")
    conn.execute(
        "INSERT INTO meta(key,value) VALUES('onboarding_completed_at',?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (_now(),))
    conn.commit()
    after = status(conn, cfg)
    return {"ok": True,
            "message": ("建档完成。" if after["can_plan"]
                        else "建档完成，但还缺训练基线："
                             f"还需 {after['baseline']['required_days'] - after['baseline']['load_days']} "
                             "个带负荷训练日才能排课。"),
            "onboarding": after}
