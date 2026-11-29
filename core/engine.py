from __future__ import annotations

import math
from datetime import date, datetime, timedelta

BANISTER_FEMALE_K = 0.86
BANISTER_FEMALE_B = 1.67

HRV_POINTS = [5, 0, -5, -10, -15, -20]
HRV_SCORES = [85, 80, 70, 55, 40, 25]
TSB_POINTS = [50, 20, 0, -70, -100, -170]
TSB_SCORES = [90, 80, 75, 60, 50, 40]
SLEEP_POINTS = [8, 7, 6, 5]
SLEEP_SCORES = [90, 80, 60, 40]
RHR_POINTS = [0, 3, 5, 10, 15]
RHR_SCORES = [85, 75, 65, 45, 30]

STRENGTH_PATTERNS = ("squat", "hinge", "push", "pull", "core", "hang", "carry")

def _interp(xs: list[float], ys: list[float], x: float | None) -> float | None:
    if x is None:
        return None
    if x <= xs[0] and xs[0] <= xs[1]:
        return ys[0]
    if x >= xs[0] and xs[0] >= xs[1]:
        return ys[0]
    if x <= xs[-1] and xs[-1] <= xs[-2]:
        return ys[-1]
    if x >= xs[-1] and xs[-1] >= xs[-2]:
        return ys[-1]
    for i in range(len(xs) - 1):
        lo, hi = min(xs[i], xs[i + 1]), max(xs[i], xs[i + 1])
        if lo <= x <= hi:
            y0, y1 = ys[i], ys[i + 1]
            if xs[i] == xs[i + 1]:
                return y0
            return y0 + (y1 - y0) * (x - xs[i]) / (xs[i + 1] - xs[i])
    return None

def srpe_au(rpe: float | None, duration_min: float | None) -> float | None:
    if rpe is None or duration_min is None:
        return None
    return round(rpe * duration_min, 1)

def hr_trimp(duration_min, hr_avg, hr_rest, hr_max) -> float | None:
    if None in (duration_min, hr_avg, hr_rest, hr_max):
        return None
    if (hr_max - hr_rest) <= 0:
        return None
    dhr = (hr_avg - hr_rest) / (hr_max - hr_rest)
    if dhr <= 0:
        return 0.0
    val = duration_min * dhr * BANISTER_FEMALE_K * math.exp(BANISTER_FEMALE_B * dhr)
    return round(val, 2)

def compute_activity_load(
    rpe, duration_min, avg_hr, hr_rest, hr_max,
    k_bridge: float, hr_cross: bool, luteal: bool, cfg: dict,
) -> dict:
    s = srpe_au(rpe, duration_min)
    t = hr_trimp(duration_min, avg_hr, hr_rest, hr_max)

    if s is not None:
        load_final = s
        path = "srpe"
        mismatch = None
        if hr_cross and t is not None and t > 0:
            tol = cfg["load"]["luteal_mismatch_tol"] if luteal else cfg["load"]["mismatch_tol"]
            ref = k_bridge * t
            if ref > 0 and abs(s - ref) / ref > tol:
                mismatch = "srpe_hr_mismatch"
        return {
            "srpe_au": s, "hr_trimp": t, "load_final": load_final,
            "load_path_used": path, "mismatch_flag": mismatch,
        }
    if t is not None:
        return {
            "srpe_au": None, "hr_trimp": t,
            "load_final": round(k_bridge * t, 1),
            "load_path_used": "bridge_trimp", "mismatch_flag": None,
        }
    return {
        "srpe_au": None, "hr_trimp": None, "load_final": None,
        "load_path_used": None, "mismatch_flag": None,
    }

def intensity_domain(rpe=None, hr_zones_pct=None, au_per_h=None) -> str | None:
    """强度域。

    `hr_zones_pct` 是各区时间占比（b1..b5）。判定顺序：有分区占比就用占比，
    否则用 RPE，再否则用 AU/h。
    跑步的占比由 `core/hr_zones.recompute_activity` 按当前口径（默认乳酸阈，
    95% LTHR 以上计入 high）从公里分段重算，不再直接采信设备下发的 %HRmax 占比。
    """
    if isinstance(hr_zones_pct, dict) and hr_zones_pct:
        high = hr_zones_pct.get("b4", 0) + hr_zones_pct.get("b5", 0)
        if high >= 0.20:
            return "high"
        mid = hr_zones_pct.get("b3", 0)
        if high + mid >= 0.50:
            return "moderate"
        return "low"
    if rpe is not None:
        if rpe >= 7:
            return "high"
        if rpe >= 5:
            return "moderate"
        return "low"
    if au_per_h is not None:
        if au_per_h >= 600:
            return "high"
        if au_per_h >= 300:
            return "moderate"
        return "low"
    return None

def compute_fitness(loads: list[float], tau_ctl: float = 42, tau_atl: float = 7) -> list[dict]:
    ctl = atl = 0.0
    series = []
    for i, load in enumerate(loads):
        load = load or 0.0
        ctl += (load - ctl) / tau_ctl
        atl += (load - atl) / tau_atl
        series.append({
            "day": i,
            "load": load,
            "ctl": round(ctl, 2),
            "atl": round(atl, 2),
            "tsb": round(ctl - atl, 2),
            "warmup": i < 28,
        })
    return series

def compute_acwr(loads: list[float]) -> dict | None:
    lam7, lam28 = 0.25, 2 / 29
    e7 = e28 = 0.0
    for load in loads:
        load = load or 0.0
        e7 = load * lam7 + e7 * (1 - lam7)
        e28 = load * lam28 + e28 * (1 - lam28)
    if e28 <= 0:
        return None
    return {"ewma7": round(e7, 2), "ewma28": round(e28, 2), "acwr": round(e7 / e28, 3)}

def acwr_band(acwr: float, cfg: dict) -> str:
    g = cfg["acwr"]["green"]
    if acwr > cfg["acwr"]["freeze_threshold"]:
        return "red"
    if g[0] <= acwr <= g[1]:
        return "green"
    return "yellow"

def pillar_score(kind: str, value) -> float | None:
    if value is None:
        return None
    if kind == "hrv":
        return _interp(HRV_POINTS, HRV_SCORES, value)
    if kind == "tsb":
        return _interp(TSB_POINTS, TSB_SCORES, value)
    if kind == "sleep":
        return _interp(SLEEP_POINTS, SLEEP_SCORES, value)
    if kind == "rhr":
        return _interp(RHR_POINTS, RHR_SCORES, value)
    return None

def subjective_score(soreness, sleep_feel) -> float | None:
    if soreness is None or sleep_feel is None:
        return None
    score = 60 + (5 - soreness) * 8 + (sleep_feel - 3) * 5
    return max(0.0, min(100.0, score))

def compute_readiness(hrv_dev, tsb, sleep_hours, rhr_dev, soreness, sleep_feel, weights,
                      sleep_score=None, tsb_valid=True, min_pillars=2) -> dict:
    """多支柱加权。sleep_score 非空时用它替代「睡了几小时」的绝对插值。

    `tsb_valid=False` 表示 TSB 没有基线（CTL/ATL 全 0 或 warmup），此时不能拿
    TSB=0 当「负荷平衡」的证据——它会单独构成一个 75 分的支柱。
    `min_pillars` 之下返回 score=None：准备度是体检结论，不是单人指标的别名。
    """
    pillars = {}
    raw = {"hrv": hrv_dev, "rhr": rhr_dev}
    if tsb_valid:
        raw["tsb"] = tsb
    for kind, val in raw.items():
        sc = pillar_score(kind, val)
        if sc is not None:
            pillars[kind] = {"value": val, "weight": weights[kind], "score": round(sc)}

    if sleep_score is not None:
        pillars["sleep"] = {"value": sleep_hours, "weight": weights["sleep"],
                            "score": round(_clamp(sleep_score, 0, 100)),
                            "source": "sleep_state"}
    elif sleep_hours is not None:
        sc = pillar_score("sleep", sleep_hours)
        if sc is not None:
            pillars["sleep"] = {"value": sleep_hours, "weight": weights["sleep"],
                                "score": round(sc), "source": "hours_abs"}

    sub = subjective_score(soreness, sleep_feel)
    if sub is not None:
        pillars["subjective"] = {"value": None, "weight": weights["subjective"], "score": round(sub)}

    if not pillars:
        return {"score": None, "confidence": "low", "pillars": pillars,
                "insufficient": True, "reason": "无任何可用支柱"}

    if len(pillars) < max(1, int(min_pillars)):
        return {"score": None, "confidence": "low", "pillars": pillars,
                "insufficient": True,
                "reason": f"仅有 {len(pillars)} 个支柱（需 ≥{int(min_pillars)}）"}

    total_w = sum(p["weight"] for p in pillars.values())
    score = sum(p["score"] * p["weight"] for p in pillars.values()) / total_w
    n = len(pillars)
    confidence = "high" if n >= 5 else ("medium" if n >= 3 else "low")
    return {"score": round(score, 1), "confidence": confidence, "pillars": pillars}


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def evaluate_training_forecast(ctx: dict, cfg: dict) -> list[dict]:
    """当天训练预测：命中哪些情况、各自建议怎么调整。

    返回值仍用稳定的编号（G1…G11，历史沿用），`gate` 字段保留作兼容键名，
    对用户展示时称「预测项」。

    `severity` 字段的语义（新增，向后兼容：缺省视为 enforce）：
      - "enforce"  → 计划校验时真正降级/拦截
      - "observe"  → 只提示，不改计划
      - "info"     → 纯信息（例如主观强度偏低＝可能变强了）
    `ml/today.apply_gates` 只对 enforce 项生效。
    """
    f = cfg["fitness"]
    g = cfg["training_forecast"]
    items = []

    tsb = ctx.get("tsb")
    if tsb is not None and tsb <= f["tsb_hard_gate"]:
        items.append({"gate": "G2", "action": "休息日（TSB 低于硬下限）"})
    elif tsb is not None and tsb <= f["tsb_soft_gate"]:
        items.append({"gate": "G1", "action": "当日安排轻松课（TSB 低于预警线）"})

    acwr = ctx.get("acwr")
    if acwr is not None and acwr > cfg["acwr"]["freeze_threshold"]:
        items.append({"gate": "G3", "action": "质量课冻结（当日+次日）"})

    hrv_hist = ctx.get("hrv_dev_history") or []
    persist = g["luteal_persist_days"] if ctx.get("luteal_phase_confound") else g["hrv_persist_days"]
    if len(hrv_hist) >= persist and all(v is not None and v <= g["hrv_dev_threshold"] for v in hrv_hist[-persist:]):
        items.append({"gate": "G4", "action": "强度降级一档（HRV 连续偏离）",
                      "options": ["降级一档", "维持原计划", "改为轻松课"]})

    # 单日骤降：熬夜、疾病、急性压力等非训练因素也会造成大幅下跌，
    # 不能等「连续 2 天」才响应。
    hrv_today = ctx.get("hrv_dev_today")
    if hrv_today is None and hrv_hist:
        hrv_today = hrv_hist[-1]
    options = ["改为轻松课", "维持原计划", "视体感再定"]
    if hrv_today is not None:
        if hrv_today <= g["hrv_single_drop_easy"]:
            items.append({"gate": "G4c",
                          "action": f"建议当日轻松课（HRV 单日骤降 {hrv_today:.1f}%）",
                          "options": options,
                          "user_choice_required": True})
        elif hrv_today <= g["hrv_single_drop_down"]:
            items.append({"gate": "G4b",
                          "action": f"建议强度降级一档（HRV 单日骤降 {hrv_today:.1f}%）",
                          "options": options,
                          "user_choice_required": True})

    rhr_hist = ctx.get("rhr_dev_history") or []
    fever = ctx.get("fever", False)
    if fever or (len(rhr_hist) >= g["rhr_persist_days"]
                 and all(v is not None and v >= g["rhr_dev_threshold"] for v in rhr_hist[-g["rhr_persist_days"]:])):
        items.append({"gate": "G5", "action": "疾病方案（休息 + 标记疾病）"})

    if ctx.get("injury_active"):
        items.append({"gate": "G6", "action": "禁跑分支 + 按伤位限制（constraint_json）"})

    readiness = ctx.get("readiness")
    if readiness is not None and readiness < g["readiness_easy_floor"]:
        items.append({"gate": "G7", "action": "默认轻松日"})

    # 睡眠：默认只观察不拦截（sleep.g8_mode=observe）。
    # 触发条件由 core.sleep_health.g8_status 判定：分数 < min(个人 p10, 绝对下限)。
    sleep_state = ctx.get("sleep_state_score")
    sleep_h = ctx.get("sleep_hours")
    g8_mode = str(ctx.get("sleep_g8_mode", "observe")).lower()
    if g8_mode == "enforce":
        if ctx.get("sleep_g8_enforced"):
            items.append({"gate": "G8",
                          "action": f"当日不排质量课（睡眠状态分 {sleep_state:.0f}，低于个人阈值）"})
        elif sleep_state is None and sleep_h is not None and sleep_h < g["sleep_hours_floor"]:
            items.append({"gate": "G8", "action": "当日不排质量课"})

    if ctx.get("red_s_active"):
        items.append({"gate": "G9", "action": "负荷 −20~30% + 暂停减脂 + 蛋白质 1.8–2.2 g/kg"})

    cramps = ctx.get("cramps_today")
    if cramps is not None and cramps >= 7:
        items.append({"gate": "G10", "action": "当日安排轻松课（痛经 ≥7/10）"})

    # G11：主观强度残差异常（核心逻辑在 core.rpe_residual，这里只做决策映射）
    # 残差 = 实际 RPE − f(负荷)。它与负荷按构造正交，所以测的是「比预期累多少」，
    # 而不是「有多累」——这正是状态信号。默认 observe（只提示不拦截），
    # 因为它的阈值还没在真实数据上校准过。
    rp = ctx.get("rpe_residual") or {}
    quality = str(rp.get("quality") or "ok")
    if rp.get("available") and rp.get("level") in ("high", "low"):
        # 质量不足时（标签端点太多 / 换了海拔）**永不 enforce**，只提示
        mode = "observe" if quality != "ok" else str(rp.get("mode") or "observe").lower()
        caveat = {"low": "（注意：最近的课多为 RPE=1/10 端点答案，残差可信度低）",
                  "alt_shift": "（注意：最近在低/高海拔训练，%HRR→RPE 的映射会平移）",
                  }.get(quality, "")
        if rp["level"] == "high":
            items.append({
                "gate": "G11",
                "action": (rp.get("text") or "主观强度异常偏高") + caveat,
                "severity": "enforce" if mode == "enforce" else "observe",
                "mode": mode,
                "detail": {"mean_resid": rp.get("mean_resid"),
                           "n_sessions": rp.get("n_sessions"),
                           "threshold": rp.get("threshold_high"),
                           "quality": quality,
                           "alt_shift": rp.get("alt_shift")},
                "options": ["改为轻松课", "维持原计划", "查看最近几场"],
                "user_choice_required": mode != "enforce",
            })
        else:
            # 偏低通常是好消息（体能提升/状态好），只作信息项，永不降级
            items.append({
                "gate": "G11",
                "action": (rp.get("text") or "主观强度异常偏低（可能是体能提升）") + caveat,
                "severity": "info",
                "mode": mode,
                "detail": {"mean_resid": rp.get("mean_resid"),
                           "n_sessions": rp.get("n_sessions"),
                           "threshold": rp.get("threshold_low"),
                           "quality": quality,
                           "alt_shift": rp.get("alt_shift")},
            })

    return items


# 兼容旧调用名；新代码请用 evaluate_training_forecast
evaluate_gates = evaluate_training_forecast

def evaluate_reds(ctx: dict, cfg: dict) -> dict:
    r = cfg["reds"]
    triggers = []

    if ctx.get("weight_drop_pct") is not None and ctx["weight_drop_pct"] <= -r["weight_drop_pct"]:
        triggers.append("T1")
    hrv_hist = ctx.get("hrv_dev_history") or []
    if len(hrv_hist) >= r["hrv_dev_persist_days"] and all(
        v is not None and v <= cfg["training_forecast"]["hrv_dev_threshold"] for v in hrv_hist[-r["hrv_dev_persist_days"]:]
    ):
        triggers.append("T2")
    rhr_hist = ctx.get("rhr_dev_history") or []
    if len(rhr_hist) >= r["hrv_dev_persist_days"] and all(
        v is not None and v >= r["rhr_dev_persist_pct"] for v in rhr_hist[-r["hrv_dev_persist_days"]:]
    ):
        triggers.append("T3")
    if ctx.get("completion_below_70_weeks", 0) >= 2 and ctx.get("quality_rpe_median", 0) >= 7:
        triggers.append("T4")
    if ctx.get("cycle_irregular") or ctx.get("cycle_missed"):
        triggers.append("T5")

    active = len(triggers) > 0
    actions = []
    if active:
        lo, hi = r["load_reduction_pct"]
        actions.append(f"负荷下调 {lo}–{hi}%")
        actions.append("暂停减脂建议")
        actions.append(f"蛋白质目标 {r['protein_g_per_kg'][0]}–{r['protein_g_per_kg'][1]} g/kg")
        actions.append("写操作自动升级 S2 确认级")
        if "T5" in triggers:
            actions.append("建议就医评估（月经紊乱）")
    return {"active": active, "triggers": triggers, "actions": actions}

_DAY_ORDER = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

def _day_index(s: dict) -> int:
    d = s.get("date")
    if isinstance(d, str):
        if d in _DAY_ORDER:
            return _DAY_ORDER[d]
        try:
            return date.fromisoformat(d[:10]).weekday()
        except Exception:
            return 0
    return 0

def interference_conflicts(sessions: list[dict], cut_mode: bool = False) -> list[dict]:
    conflicts = []
    by_date = {}
    for s in sessions:
        by_date.setdefault(s.get("date"), []).append(s)

    dated = sorted(sessions, key=_day_index)

    for i, a in enumerate(dated):
        for b in dated[i + 1:]:
            gap = _day_index(b) - _day_index(a)
            if gap > 2:
                break
            pa, pb = a.get("pattern"), b.get("pattern")
            if gap == 1:
                if (pa in ("squat", "hinge") and (a.get("rpe") or 0) >= 7
                        and pb == "lower_impact" and b.get("intensity") == "high"):
                    conflicts.append({"pair": (a.get("slot"), b.get("slot")), "rule": "R4",
                                      "message": "下肢大重量(RPE≥7)后 24h 内不应安排跑步质量课"})
                if (pa == "lower_impact" and (a.get("duration_min") or 0) >= 90
                        and pb in ("squat", "hinge")):
                    conflicts.append({"pair": (a.get("slot"), b.get("slot")), "rule": "R4",
                                      "message": "长距离(≥90min)后 24h 内不应安排下肢力量"})
                if pa == "upper_pull_finger" and a.get("intensity") == "high" and pb in ("pull", "push"):
                    conflicts.append({"pair": (a.get("slot"), b.get("slot")), "rule": "R4",
                                      "message": "高强度攀岩后 24–48h 内不应安排上肢拉类力量"})
            if gap < 2 and ((pa == "hang" and pb == "upper_pull_finger")
                            or (pa == "upper_pull_finger" and pb == "hang")):
                conflicts.append({"pair": (a.get("slot"), b.get("slot")), "rule": "R4",
                                  "message": "指力板与攀岩需间隔 ≥48h（双向）"})

    for d, sess in by_date.items():
        if len(sess) < 2:
            continue
        rpe_sum = sum((s.get("rpe") or 0) for s in sess)
        if rpe_sum >= 15:
            conflicts.append({"pair": (d, "次日"), "rule": "R15",
                              "message": f"同日双课 RPE 之和 {rpe_sum} ≥ 15 → 次日不排质量课"})
    return conflicts

def _hhmm_min(v) -> int:
    """"HH:MM" → 分钟数。无法解析时返回 0（可用时段不可读时宁可不报错）。"""
    try:
        h, m = str(v).split(":")[:2]
        return int(h) * 60 + int(m)
    except (ValueError, AttributeError):
        return 0


def validate_week_plan(week: dict, ctx: dict, cfg: dict) -> list[dict]:
    results = []
    sessions_all = []
    quality_count = 0
    rest_zero_days = 0
    weekly_au = 0.0
    long_au = 0.0
    low_au = 0.0
    total_au = 0.0

    for day, d in week.items():
        sess = d.get("sessions", []) if isinstance(d, dict) else []
        if not sess:
            rest_zero_days += 1
        day_au = 0.0
        for s in sess:
            s = dict(s)
            s["date"] = day
            s["slot"] = s.get("slot", "")
            au = s.get("planned_au") or 0
            rpe = s.get("planned_rpe") or 0
            day_au += au
            total_au += au
            sessions_all.append(s)
            if s.get("slot") in ("primary_quality", "primary_quality_2"):
                quality_count += 1
            if s.get("slot") == "primary_long":
                long_au += au
            if (rpe or 0) <= 4:
                low_au += au
        weekly_au += day_au

        chronic = ctx.get("chronic_load")
        budget_au = ctx.get("weekly_budget_au")
        day_cap = None
        if budget_au:
            share = float((cfg.get("validation") or {}).get("max_day_share_of_week", 0.45))
            day_cap = budget_au * share
        elif chronic:
            day_cap = chronic * cfg["fitness"]["r1_daily_cap_ratio"]
        if day_cap and day_au > day_cap:
            results.append({"rule": "R1", "level": "REJECT",
                            "evidence": f"{day}: {day_au} AU > {round(day_cap, 1)} AU",
                            "message": f"{day} 负荷超过单日上限（周预算的 "
                                       f"{round(day_cap / budget_au * 100) if budget_au else '—'}%）"})

    q_max = 2 if ctx.get("cut_mode") else 3
    if quality_count > q_max:
        results.append({"rule": "R2", "level": "REJECT",
                        "evidence": f"质量课 {quality_count} > {q_max}",
                        "message": "质量课数量超限"})

    rest_min = 2 if ctx.get("cut_mode") else 1
    if rest_zero_days < rest_min:
        results.append({"rule": "R3", "level": "REJECT",
                        "evidence": f"零负荷日 {rest_zero_days} < {rest_min}",
                        "message": "零负荷日不足"})

    for c in interference_conflicts(sessions_all, ctx.get("cut_mode", False)):
        if c["rule"] == "R4":
            results.append({"rule": "R4", "level": "REJECT", "evidence": str(c["pair"]),
                            "message": c["message"]})

    forecast_hits = ctx.get("forecast_hits") or []
    if forecast_hits and quality_count > 0:
        results.append({"rule": "R5", "level": "REJECT",
                        "evidence": f"预测项 {forecast_hits} 命中期间有 {quality_count} 节质量课",
                        "message": "预测项命中期间不排质量课"})

    if total_au > 0 and long_au > 0.30 * total_au:
        results.append({"rule": "R6", "level": "WARN",
                        "evidence": f"长距离 {long_au} AU 占 {round(long_au/total_au*100)}%",
                        "message": "长距离占比超 30%"})

    # R7：低强度**时间**占比（不是负荷占比）。负荷口径下 45 min @ RPE 8
    # 等于 120 min @ RPE 3，按负荷算永远不达标，也不符合极化模型的本意。
    # 目标随周预算分档（量越大要求越高），只统计耐力项目——攀岩/力量不属于极化分布。
    endurance = ctx.get("endurance_sports") or ("run",)
    end_sessions = [s for s in sessions_all if s.get("sport_id") in endurance]
    end_min = sum(int(s.get("planned_min") or 0) for s in end_sessions)
    end_low = sum(int(s.get("planned_min") or 0) for s in end_sessions
                  if (s.get("planned_rpe") or 0) <= 4)
    budget = ctx.get("weekly_budget_au") or ctx.get("chronic_load", 0) * 7
    if end_min > 0 and budget:
        from .templates import low_time_target
        tgt = low_time_target(budget, cfg)
        share = end_low / end_min
        if share < tgt["target"] - 1e-6:
            results.append({
                "rule": "R7", "level": "WARN",
                "evidence": (f"耐力课低强度时间 {round(share*100)}% < 目标 "
                             f"{round(tgt['target']*100)}%（周预算 {int(budget)} AU 档）"),
                "message": "低强度（极化分布）时间占比不足，应把高强度课压到下限、把时间换成轻松课"})

    prev = ctx.get("prev_week_load")
    band = ctx.get("acwr_band", "green")
    if prev and prev > 0:
        growth = (total_au - prev) / prev
        if (band == "green" and growth > 0.08) or (band in ("yellow", "red") and growth > 0):
            results.append({"rule": "R8", "level": "WARN",
                            "evidence": f"周负荷增幅 {round(growth*100)}%（{band}）",
                            "message": "周负荷增幅超限"})

    heavy_days = ctx.get("cycle_heavy_flow_dates") or set()
    if ctx.get("history_heavy_cramps"):
        for s in sessions_all:
            if s["date"] in heavy_days and (s.get("planned_rpe") or 0) >= 7:
                results.append({"rule": "R9", "level": "WARN",
                                "evidence": f"{s['date']} 强度课落在预测 heavy flow 日",
                                "message": "强度课落在预测经量高峰日（历史痛经）"})
                break

    target = ctx.get("template_target_au")
    if target and target > 0 and abs(total_au - target) / target > 0.15:
        results.append({"rule": "R10", "level": "WARN",
                        "evidence": f"周总量 {round(total_au)} vs 模板 {round(target)}",
                        "message": "周总量偏离模板目标超 15%（LLM 裁量越界）"})

    if ctx.get("week_index_in_block") == 4 and not ctx.get("block_reduced"):
        results.append({"rule": "R11", "level": "WARN",
                        "evidence": "第 4 周未减量 −30~40%",
                        "message": "4 周循环第 4 周应减量"})

    if forecast_hits and not ctx.get("forecast_load_reduced"):
        results.append({"rule": "R12", "level": "WARN",
                        "evidence": "预测项命中期间周总量未按建议下调",
                        "message": "预测项命中期间应下调周总量"})

    inj = ctx.get("injury_constraints") or {}
    forbid = inj.get("forbid") or []
    limit = inj.get("limit") or {}
    for s in sessions_all:
        if s.get("pattern") in forbid:
            results.append({"rule": "R13", "level": "REJECT",
                            "evidence": f"禁排项 {s.get('pattern')}",
                            "message": f"违反伤病约束（禁止 {s.get('pattern')}）"})
            break
        if limit.get("climb") == "volume_only" and s.get("sport_id") == "climb" and s.get("intensity") == "high":
            results.append({"rule": "R13", "level": "REJECT",
                            "evidence": "攀岩限容量却排强度",
                            "message": "伤病约束：攀岩仅限容量（禁强度/指力）"})
            break

    cal = ctx.get("calendar_grid") or {}
    windows = cal.get("windows") or []
    if windows:
        by_day: dict[str, list[dict]] = {}
        for w in windows:
            d = str(w.get("day") or "").strip().lower()[:3]
            by_day.setdefault(d, []).append(w)
        by_date: dict[str, list[dict]] = {}
        for s in sessions_all:
            by_date.setdefault(s.get("date"), []).append(s)
        for day, sess in by_date.items():
            day_w = by_day.get(day) or []
            if not day_w:
                results.append({"rule": "R14", "level": "WARN",
                                "evidence": f"{day} 有 {len(sess)} 节课，但可用时段里没有这一天",
                                "message": "槽位落在可用时间窗口之外"})
                continue
            capacity = sum(_hhmm_min(w.get("end")) - _hhmm_min(w.get("start"))
                           for w in day_w)
            need = sum(int(s.get("planned_min") or 0) for s in sess)
            if capacity > 0 and need > capacity:
                results.append({"rule": "R14", "level": "WARN",
                                "evidence": f"{day} 需 {need} min，可用 {capacity} min",
                                "message": "当天课量超过可用时段总长，需拆课或换日"})
                continue
            venues = {w.get("venue") for w in day_w if w.get("venue")}
            for s in sess:
                venue = s.get("venue_need")
                if venue and venue not in venues:
                    results.append({"rule": "R14", "level": "WARN",
                                    "evidence": f"槽位 {s.get('slot')} 需要 {venue}，{day} 无该场地窗口",
                                    "message": "槽位落在可用时间窗口之外"})
                    break

    r15 = [c for c in interference_conflicts(sessions_all, ctx.get("cut_mode", False)) if c["rule"] == "R15"]
    if r15:
        days = sorted(week.keys())
        for c in r15:
            d = c["pair"][0]
            if d in days:
                idx = days.index(d)
                if idx + 1 < len(days):
                    nxt = week[days[idx + 1]].get("sessions", [])
                    if any(s.get("slot") in ("primary_quality", "primary_quality_2") for s in nxt):
                        results.append({"rule": "R15", "level": "WARN",
                                        "evidence": f"{d} 双课 RPE 和 ≥15，次日有质量课",
                                        "message": "同日双课 RPE 和 ≥15 时次日不应有质量课"})
                        break

    meso = ctx.get("mesocycle_states") or {}
    prog_skill = [sid for sid, st in meso.items() if st == "progression" and sid not in ("strength",)]
    if len(prog_skill) > 1:
        results.append({"rule": "R16", "level": "REJECT",
                        "evidence": f"同时峰化：{prog_skill}",
                        "message": "同一周最多 1 个技能型运动处于 progression"})

    if ctx.get("below_floor_prev_week"):
        floor = ctx.get("maintenance_floor") or {}
        for sport_id, min_s in floor.items():
            cnt = sum(1 for s in sessions_all if s.get("sport_id") == sport_id)
            if cnt < min_s:
                results.append({"rule": "R17", "level": "WARN",
                                "evidence": f"{sport_id} 本周 {cnt} < {min_s}",
                                "message": f"连续 2 周低于 {sport_id} 最低频率底线"})

    return results

def summarize_validation(results: list[dict]) -> tuple[str, list[str]]:
    if any(r["level"] == "REJECT" for r in results):
        return "REJECT", [r["message"] for r in results]
    warns = [r["message"] for r in results if r["level"] == "WARN"]
    if warns:
        return "WARN+PASS", warns
    return "PASS", []
