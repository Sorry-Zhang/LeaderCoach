from __future__ import annotations

import json
from pathlib import Path

def load_templates(cfg: dict) -> dict:
    root = Path(cfg["_root"]) / "templates"
    out = {}
    for p in sorted(root.glob("T*.json")):
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out

def _pick_modifier(mod) -> float:
    if isinstance(mod, (list, tuple)):
        return (mod[0] + mod[1]) / 2.0
    return float(mod)

def budget_formula(ctl: float, modifier: float) -> float:
    return round(7 * ctl * modifier)

def _round5(x: float) -> int:
    return int(round(x / 5.0) * 5)


def select_template(state: dict, cfg: dict) -> dict:
    if state.get("red_s_active"):
        return {"template_id": "T6_reds", "t4_level": None}
    if state.get("injury_active"):
        return {"template_id": "T6_injury", "t4_level": None}

    days_to_race = state.get("days_to_race")
    if days_to_race is not None and 1 <= days_to_race <= 10:
        return {"template_id": "T5_taper", "t4_level": None}

    tsb = state.get("tsb")
    acwr = state.get("acwr")
    if (tsb is not None and tsb <= -170) or (acwr is not None and acwr > 1.5):
        return {"template_id": "T4_transform", "t4_level": "hard"}
    if (tsb is not None and tsb <= -100) or (acwr is not None and acwr >= 1.3):
        return {"template_id": "T4_transform", "t4_level": "soft"}

    if state.get("block_week") == 4:
        return {"template_id": "T3_deload", "t4_level": None}

    completion = state.get("completion_pct")
    if completion is not None and completion < cfg["templates"]["completion_t1_threshold"]:
        return {"template_id": "T1_base", "t4_level": None}
    if (completion is not None and completion >= cfg["templates"]["completion_t2_threshold"]
            and state.get("acwr_band") == "green"
            and not (state.get("forecast_history") or state.get("gate_history"))):
        return {"template_id": "T2_progress", "t4_level": None}
    return {"template_id": "T1_base", "t4_level": None}


# ── 时长与负荷的唯一口径：AU = RPE × 分钟（sRPE） ──────────────
#
# 曾经：模板写死 `planned_min`（如周日 110 min），而 `planned_au` 来自
# `周预算 × pct`。两个数各自演化，于是空库能出现「110 min / AU 11」。
# 现在：模板的分钟是训练设计（单次课该多长），AU 由 sRPE 算出；
# 周预算是**上限**：模板周量超过 7×CTL 时等比压缩时长，压不下去就降课，
# 任何时候都保持 `AU = RPE × min` 这个恒等式。

# 单次课的下限（压得太短就不再是同一节课了）
FLOOR_MIN = {"run": 20, "strength": 20, "climb": 40, "other": 30}
SLOT_FLOOR = {"primary_long": 40, "primary_quality": 25,
              "primary_quality_2": 25, "primary_easy": 20}
# 降课顺序：支撑 → 次要 → 第 2 次质量课 → 轻松跑
DROP_PREFIX_ORDER = ("support_", "secondary_", "primary_quality_2", "primary_easy")
PROTECTED_SLOTS = ("primary_long", "primary_quality")


def session_au(s: dict) -> int:
    """单节课的 sRPE 负荷（唯一口径）。"""
    rpe = s.get("planned_rpe") or 0
    mins = s.get("planned_min") or 0
    return int(round(rpe * mins))


def resync_from_minutes(s: dict) -> dict:
    """AU := RPE × 分钟（时长是设计量，负荷随之后果）。"""
    if s.get("planned_min") and s.get("planned_rpe"):
        s["planned_au"] = session_au(s)
        s["duration_source"] = "srpe"
    return s


def resync_from_au(s: dict) -> dict:
    """分钟 := AU ÷ RPE（负荷是设计量时用这个方向）。"""
    rpe = s.get("planned_rpe") or 0
    au = s.get("planned_au") or 0
    if rpe and au:
        s["planned_min"] = max(5, _round5(au / rpe))
        s["planned_au"] = session_au(s)
        s["duration_source"] = "srpe_inverse"
    return s


def _floor_min(s: dict) -> int:
    slot = s.get("slot") or ""
    if slot in SLOT_FLOOR:
        return SLOT_FLOOR[slot]
    return FLOOR_MIN.get(s.get("sport_id"), 20)


def _week_au(days: dict) -> int:
    return sum(session_au(s) for d in days.values() for s in d.get("sessions") or [])


def _fix_day_type(d: dict) -> None:
    sess = d.get("sessions") or []
    if not sess:
        d["day_type"] = "rest_zero"
    elif len(sess) == 1 and d.get("day_type") == "double":
        d["day_type"] = "single"


def _drop_candidate(days: dict):
    """选一节最不痛的课切掉。返回 (day, index) 或 None。"""
    quality_left = sum(1 for d in days.values() for s in d.get("sessions") or []
                       if s.get("slot") == "primary_quality")
    for prefix in DROP_PREFIX_ORDER:
        best = None
        for day, d in days.items():
            for i, s in enumerate(d.get("sessions") or []):
                slot = s.get("slot") or ""
                if not slot.startswith(prefix):
                    continue
                if slot in PROTECTED_SLOTS:
                    continue
                if slot == "primary_quality" and quality_left <= 1:
                    continue
                au = session_au(s)
                if best is None or au > best[2]:      # 同类里先切最大的，收敛快
                    best = (day, i, au)
        if best is not None:
            return best[0], best[1]
    return None


def scale_week_to_budget(days: dict, budget_au: float) -> dict:
    """把一周课表压进周预算（`7 × CTL × modifier`），不放大。

    1. 先把每节课的 AU 重算为 sRPE（吸掉上游改 RPE 留下的不一致）；
    2. 总量 > 预算 → 等比压缩时长，每节不低于槽位下限；
    3. 还超 → 按支撑/次要/第 2 次质量课/轻松跑的顺序降课，直到进预算或切无可切。

    返回审计信息（`au_trace`），让「为什么这周只有 4 节课」可回答。
    """
    for d in days.values():
        for s in d.get("sessions") or []:
            resync_from_minutes(s)

    meta = {"budget_au": int(round(budget_au or 0)),
            "template_au": _week_au(days),
            "compressed": False, "dropped": []}
    if not budget_au or meta["template_au"] <= 0:
        meta["planned_au_total"] = meta["template_au"]
        return meta

    if meta["template_au"] > budget_au:
        factor = budget_au / meta["template_au"]
        for d in days.values():
            for s in d.get("sessions") or []:
                if not (s.get("planned_min") and s.get("planned_rpe")):
                    continue
                s["planned_min"] = max(_floor_min(s), _round5(s["planned_min"] * factor))
                resync_from_minutes(s)
        meta["compressed"] = True
        meta["scale_factor"] = round(factor, 3)

    guard = 0
    while _week_au(days) > budget_au * 1.05 and guard < 12:
        pick = _drop_candidate(days)
        if pick is None:
            break
        day, idx = pick
        s = days[day]["sessions"].pop(idx)
        meta["dropped"].append(f"{day}:{s.get('slot')}")
        _fix_day_type(days[day])
        guard += 1

    meta["planned_au_total"] = _week_au(days)
    meta["over_budget"] = meta["planned_au_total"] > budget_au * 1.05
    return meta

def _render(template: dict) -> dict:
    days = {}
    for day, d in template["days"].items():
        sessions = []
        for s in d["sessions"]:
            s = dict(s)
            resync_from_minutes(s)
            sessions.append(s)
        days[day] = {"day_type": d["day_type"], "sessions": sessions}
    return days

def _scale_week(days: dict, factor: float) -> dict:
    out = {}
    for day, d in days.items():
        sessions = []
        for s in d["sessions"]:
            s = dict(s)
            if s.get("planned_min"):
                s["planned_min"] = max(_floor_min(s), _round5(s["planned_min"] * factor))
                resync_from_minutes(s)
            sessions.append(s)
        out[day] = {"day_type": d["day_type"], "sessions": sessions}
    return out

def _limit_quality(days: dict, quality_max: int) -> dict:
    count = 0
    for day, d in days.items():
        for s in d["sessions"]:
            if s.get("slot") in ("primary_quality", "primary_quality_2"):
                if count >= quality_max:
                    s["slot"] = "primary_easy"
                    s["planned_rpe"] = 3
                    s["structure"] = None
                    resync_from_minutes(s)
                count += 1
    return days

EASY_CONVERT_CAP_MIN = 60   # 未声明项目的槽位转成轻松有氧时，单次不超过这个时长


def _rebalance_unregistered(days: dict, registry: list[dict] | None) -> dict:
    """把用户没声明项目的槽位**转成轻松有氧**，而不是直接丢掉。

    模板的 run/climb/strength 组合是开发者的。只声明跑步的人不该拿到攀岩课，
    但直接把攀岩槽位删掉会让剩下的质量课吃掉全部预算（实测质量课占 45%，
    R7「低强度 ≥75%」只能靠 WARN 放行）。对跑步运动员来说，那段时间的正确
    去处是**轻松跑量**——easy 跑量恰恰是最缺的一块（见 docs/hypotheses.md H-009）。

    转换规则：
      - 目标项目 = `run`（若已声明）否则第一个 run_family；没有跑步项目时退回「丢弃」；
      - `slot` 改为 `primary_easy`、`planned_rpe` 降到 3、时长取
        `min(原时长, EASY_CONVERT_CAP_MIN)`（90 min 攀岩不会变成 90 min 慢跑）；
      - 保留原槽位的 `notes` 并注明来源，便于审计。
    registry 为空（未声明）时不动：保持模板原貌，由 onboarding 门控负责拦住。
    """
    if not registry:
        return days
    active = {r.get("sport_id"): r for r in registry
              if isinstance(r, dict) and r.get("active", 1)}
    if not active:
        return days
    run_family = [sid for sid, r in active.items() if r.get("family") == "run_family"]
    target = "run" if "run" in active else (run_family[0] if run_family else None)

    for day, d in days.items():
        kept = []
        for s in d.get("sessions") or []:
            if s.get("sport_id") in active:
                kept.append(s)
                continue
            if target is None:
                continue          # 没有任何跑步项目：退回「丢掉」
            conv = dict(s)
            conv.update({
                "slot": "primary_easy",
                "sport_id": target,
                "pattern": "lower_impact",
                "planned_rpe": 3,
                "planned_min": min(int(s.get("planned_min") or EASY_CONVERT_CAP_MIN),
                                   EASY_CONVERT_CAP_MIN),
                "structure": None,
                "pace_zone": "E",
                "notes": (s.get("notes") or "")
                         + f" 未声明 {s.get('sport_id')} → 改为轻松有氧",
            })
            resync_from_minutes(conv)
            kept.append(conv)
        # 必须无条件写回：转换是「替换」而不是「删除」，课数不变
        d["sessions"] = kept
        if not kept:
            d["day_type"] = "rest_zero"
        elif len(kept) == 1 and d.get("day_type") == "double":
            d["day_type"] = "single"
    return days


EASY_SPREAD_CAP_MIN = 120     # 单节轻松课的上限（再长就该另开一节）


def low_time_target(budget_au: float, cfg: dict | None = None) -> dict:
    """低强度（RPE≤4）时间占比目标，按周预算分档。

    依据：极化训练模型里「量越大，低强度占比越高」——总量 500 AU 的新手必须有
    一部分阈值刺激，而 2500 AU 的运动员如果不把 75–80% 的时间放在低强度，
    恢复和线粒体适应都跟不上。档位是配置项（`validation.low_intensity_time_targets`），
    不写死在引擎里。
    """
    tiers = ((cfg or {}).get("validation") or {}).get("low_intensity_time_targets") or []
    if not tiers:
        tiers = [[600, 0.65], [1200, 0.70], [2000, 0.75], [100000, 0.80]]
    for bound, share in sorted(tiers, key=lambda x: float(x[0])):
        if budget_au <= float(bound):
            return {"target": float(share), "tier_max_budget": float(bound),
                    "budget_au": int(round(budget_au or 0))}
    bound, share = max(tiers, key=lambda x: float(x[0]))
    return {"target": float(share), "tier_max_budget": float(bound),
            "budget_au": int(round(budget_au or 0))}


def _endurance_sessions(days: dict, endurance_sports) -> list[dict]:
    return [s for d in days.values() for s in d.get("sessions") or []
            if s.get("sport_id") in endurance_sports]


def rebalance_intensity(days: dict, budget_au: float, cfg: dict | None = None,
                        endurance_sports=("run",)) -> dict:
    """把训练内容往目标强度分布上调：耐力课的高强度先降到下限，再把余量换成轻松时长。

    为什么需要：模板的强度构成是作者的（质量课 + 攀岩 + 力量都在 RPE 5–8），
    一个真实跑者的低强度时间占比通常在 80%+。目标是**时间占比**而不是负荷占比——
    负荷会让 45 min @ RPE 8 等于 120 min @ RPE 3，按负荷算永远不达标。
    """
    endurance = set(endurance_sports or ("run",))
    meta = {"target": None, "moved_min": 0, "trimmed": [], "added": []}
    sessions = _endurance_sessions(days, endurance)
    if not sessions:
        return meta
    tgt = low_time_target(budget_au, cfg)
    meta["target"] = round(tgt["target"], 2)
    meta["before_share"] = round(_low_share(sessions), 3)

    for _ in range(4):
        share = _low_share(sessions)
        if share >= tgt["target"]:
            break
        # 1) 高强度（RPE≥5）先降到槽位下限，腾出预算与时间
        freed_au = 0.0
        for s in sorted(sessions, key=lambda x: -(x.get("planned_rpe") or 0)):
            if (s.get("planned_rpe") or 0) <= 4:
                continue
            floor = _floor_min(s)
            cur = int(s.get("planned_min") or 0)
            if cur > floor:
                s["planned_min"] = floor
                resync_from_minutes(s)
                freed_au += (s.get("planned_rpe") or 0) * (cur - floor)
                meta["trimmed"].append(f"{s.get('slot')} -{cur - floor} min")
        # 2) 用预算余量把轻松时长补回去
        total_au = sum(session_au(s) for d in days.values() for s in d.get("sessions") or [])
        headroom = max(0.0, (budget_au or 0) - total_au)
        share = _low_share(sessions)
        if share >= tgt["target"]:
            break
        tot_min = sum(int(s.get("planned_min") or 0) for s in sessions)
        low_min = sum(int(s.get("planned_min") or 0) for s in sessions
                      if (s.get("planned_rpe") or 0) <= 4)
        t = tgt["target"]
        if t >= 1:
            break
        need_min = (t * tot_min - low_min) / (1 - t)      # 需要新增的轻松分钟
        if need_min <= 0:
            break
        need_min = int(min(need_min, headroom / 3.0))      # 3 ≈ 轻松课 RPE
        if need_min <= 0:
            break
        added = _spread_minutes(days, endurance, need_min, budget_au=budget_au,
                                cfg=cfg)
        meta["moved_min"] += added
        if added:
            meta["added"].append(f"+{added} min 轻松")
        if added <= 0:
            break

    meta["after_share"] = round(_low_share(sessions), 3)
    meta["met"] = meta["after_share"] >= tgt["target"]
    return meta


def _low_share(sessions: list[dict]) -> float:
    tot = sum(int(s.get("planned_min") or 0) for s in sessions)
    if not tot:
        return 1.0
    low = sum(int(s.get("planned_min") or 0) for s in sessions
              if (s.get("planned_rpe") or 0) <= 4)
    return low / tot


def _spread_minutes(days: dict, endurance: set, minutes: int,
                    budget_au: float | None = None, cfg: dict | None = None) -> int:
    """把 `minutes` 分钟加到耐力轻松课上，单节受两道上限约束：

    1. 时长上限 `EASY_SPREAD_CAP_MIN`（再长就该另开一节）；
    2. 负荷上限：单日不超过周预算的 `validation.max_day_share_of_week`
       —— 否则调节会把长距离堆成「一天吃完整周」，被 R1 拦下。
    """
    share_cap = float(((cfg or {}).get("validation") or {}).get(
        "max_day_share_of_week", 0.45))
    cands = []
    for d in days.values():
        for s in d.get("sessions") or []:
            if s.get("sport_id") in endurance and (s.get("planned_rpe") or 0) <= 4:
                cands.append(s)
    # 先摊到已有分钟少的轻松课（避免全部堆进长距离），再轮到长距离
    cands.sort(key=lambda s: (s.get("slot") == "primary_long",
                              s.get("planned_min") or 0))
    left = int(minutes)
    added = 0
    for s in cands:
        if left <= 0:
            break
        room = EASY_SPREAD_CAP_MIN - int(s.get("planned_min") or 0)
        rpe = s.get("planned_rpe") or 3
        if budget_au:
            au_cap = budget_au * share_cap
            min_by_au = int(au_cap / rpe) - int(s.get("planned_min") or 0)
            room = min(room, min_by_au)
        if room <= 0:
            continue
        take = min(room, left)
        s["planned_min"] = int(s.get("planned_min") or 0) + take
        resync_from_minutes(s)
        left -= take
        added += take
    return added


def _pack(template_id: str, budget_au: float, days: dict,
          registry: list[dict] | None) -> dict:
    days = _rebalance_unregistered(days, registry)
    trace = scale_week_to_budget(days, budget_au)
    return {"template_id": template_id, "week_budget_au": round(budget_au),
            "days": days, "au_trace": trace}


def build_week(template_id: str, budget: float, cfg: dict, prev_week: dict | None = None,
               t4_level: str | None = None, injury_constraints: dict | None = None,
               registry: list[dict] | None = None) -> dict:
    templates = load_templates(cfg)
    t = templates.get(template_id)
    if t is None:
        raise KeyError(f"未知模板 {template_id}")

    if t.get("transform"):
        level = t4_level or "soft"
        spec = t[level]
        mod = _pick_modifier(spec["budget_modifier"])
        if prev_week:
            base = prev_week.get("days", prev_week) if isinstance(prev_week, dict) else prev_week
            days = _limit_quality(_scale_week(base, mod), spec.get("quality_max", 1))
        else:
            days = _limit_quality(_render(templates["T1_base"]), spec.get("quality_max", 1))
        return _pack(template_id, budget * mod, days, registry)

    if t.get("branch") == "injury":
        mod = _pick_modifier(t["budget_modifier"])
        days = _render(templates["T1_base"])
        days = _apply_injury(days, injury_constraints or {}, registry or [])
        return _pack(template_id, budget * mod, days, registry)

    if t.get("branch") == "reds":
        mod = _pick_modifier(t["budget_modifier"])
        days = _render(templates["T1_base"])
        days = _apply_reds(days, t)
        return _pack(template_id, budget * mod, days, registry)

    mod = _pick_modifier(t.get("budget_modifier", 1.0))
    return _pack(template_id, budget * mod, _render(t), registry)

def _apply_injury(days: dict, constraints: dict, registry: list[dict]) -> dict:
    forbid = constraints.get("forbid") or []
    limit = constraints.get("limit") or {}
    has_rehab = any(r.get("pattern") == "lower_cardio" and r.get("active") for r in registry)
    for day, d in days.items():
        for s in d["sessions"]:
            if "run" in (s.get("sport_id") or "") and "run" in forbid:
                if has_rehab:
                    s["sport_id"] = next(r["sport_id"] for r in registry if r.get("pattern") == "lower_cardio")
                    s["pattern"] = "lower_cardio"
                    s["slot"] = "rehab_easy"
                else:
                    s["_drop"] = True
            if s.get("sport_id") == "climb" and limit.get("climb") == "volume_only":
                s["forbidden"] = list(set(s.get("forbidden") or []) | {"intensity", "hangboard"})
        d["sessions"] = [s for s in d["sessions"] if not s.get("_drop")]
    return days

def _apply_reds(days: dict, t: dict) -> dict:
    notes_forced = t["rules"]["notes_forced"]
    for day, d in days.items():
        for s in d["sessions"]:
            if s.get("slot") in ("primary_quality", "primary_quality_2"):
                s["slot"] = "primary_easy"
                s["planned_rpe"] = 3
                s["structure"] = None
            if s.get("slot") in ("secondary_intensity",):
                s["forbidden"] = list(set(s.get("forbidden") or []) | {"intensity", "hangboard"})
            s["notes"] = (s.get("notes") or "") + (" " + notes_forced if notes_forced not in (s.get("notes") or "") else "")
    return days


def ensure_quality_sessions(week: dict, required: int, cfg: dict) -> dict:
    """保证一周内有 `required` 次质量课（run）。

    为什么需要：`T1_base` 只给 1 次（周二 `primary_quality`），唯一给 2 次的是
    `T2_progress`，而它要过完成率/ACWR/无预测项三道门槛——实测 57% 的周次退回 T1，
    于是「每周 2 次质量课」在结构上做不到。这是"抬速度上限不足"的直接机制
    （`docs/hypotheses.md` H-011）。

    做法：从 `T2_progress` 取 `primary_quality_2` 的定义，把周六的 `primary_easy`
    **升级**为质量课（课数守恒，不加课）。若已经有 `required` 次则不动。
    `required <= 1` 时直接返回。
    """
    if not required or required <= 1:
        return week
    quality_slots = ("primary_quality", "primary_quality_2")
    have = sum(1 for d in week["days"].values() for s in d["sessions"]
               if s.get("slot") in quality_slots and s.get("sport_id") == "run")
    if have >= required:
        return week

    t2 = load_templates(cfg).get("T2_progress") or {}
    donor = None
    for d in (t2.get("days") or {}).values():
        for s in d.get("sessions") or []:
            if s.get("slot") == "primary_quality_2" and s.get("sport_id") == "run":
                donor = s
                break
        if donor:
            break
    if donor is None:
        return week

    days = {k: {**v, "sessions": [dict(s) for s in v.get("sessions") or []]}
            for k, v in week["days"].items()}
    # 优先把「非长跑、非力量」的轻松跑升级，避免动 long run
    for day in ("sat", "wed", "fri", "thu", "mon"):
        if have >= required:
            break
        d = days.get(day)
        if not d:
            continue
        for s in d["sessions"]:
            if (s.get("sport_id") == "run" and s.get("slot") == "primary_easy"
                    and not s.get("optional")):
                s.update({
                    "slot": "primary_quality_2",
                    "planned_rpe": donor.get("planned_rpe", 7),
                    "structure": donor.get("structure", "temporary_stimulus"),
                    "pace_zone": donor.get("pace_zone", "R"),
                    "pct": donor.get("pct", s.get("pct", 5.0)),
                    "optional": donor.get("optional", False),
                    "notes": (s.get("notes") or "")
                             + " 升级为第 2 次质量课（课数守恒；见 H-011）",
                })
                # AU 用 sRPE（RPE×时长）：整库唯一口径是 `engine.srpe_au`。
                # 升级后的课会抬高周总量，这是 H-011 的刻意选择（质量课优先于预算相等），
                # 留由 R2/R3 与 au_trace 可见。
                resync_from_minutes(s)
                have += 1
                break
    return {**week, "days": days, "quality_count": have}
