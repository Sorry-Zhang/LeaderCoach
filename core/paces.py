"""训练配速处方：把「RPE 8 / 75 min / intervals」变成「6×1000 m @ 4:05，90 s 慢跑」。

为什么需要这个模块
------------------
`ml/training_audit.py` 的诊断结论是：引擎产出的是**负荷预算**
（`pct` / `planned_au` / `planned_rpe` / `planned_min`），**不是训练处方**。
全部模板里只有 `T5_taper.json` 有 `race_pace` 字段，`T1/T2/T3/T4/T6` 一个配速字段都没有。

后果：运动员拿到「跑 75 分钟，RPE 8，structure=intervals」，不知道每段该跑多快。
想抬速度上限的人只能凭感觉，于是滑回灰区（实测 85% 的跑量在 %HRR 0.65–0.85）。
**这不是计划"太低"，是计划"不可执行"。**

方法（Jack Daniels 的 VDOT 体系，确定性实现）
---------------------------------------------
1. 用一次**锚点成绩**（近期比赛或全力计时）反解 VDOT：
       VO2(v) = -4.60 + 0.182258·v + 0.000104·v²            v: m/min
       %Max(T) = 0.8 + 0.1894393·e^(-0.012778·T) + 0.2989558·e^(-0.1932605·T)
       VDOT = VO2(v_race) / %Max(T_race)                    T: min
2. 用 VDOT 反解各强度区的配速（在该强度的**持续时长**下求解 %Max = 目标百分比）：
       E 59–74%  /  M 75–84%  /  T 83–88%  /  I 95–100%  /  R 105–110%

**为什么必须用锚点而不是心率**：心率只能告诉你"刚才多累"，不能告诉你"能跑多快"。
这正是 `docs/hr_zone_ml_charter.md` 的核心约束——尺度只能靠外部锚点确定。

**没有锚点时本模块拒绝输出**（返回 `available=False`）。这是刻意的：
用一个没跑过全力的训练课当锚点，会把 VDOT 系统性低估 3–6 点，
进而把所有配速都开得偏慢——那正好复制了现在的问题。

文献：Daniels J. *Daniels' Running Formula*, 3rd ed. (2014)；
      Daniels J, Gilbert J. Oxygen power: performance tables for distance runners (1979).

**一个必须说明的偏差**：这对方程是 Daniels 表的拟合式，
公开实现算出的 VDOT 比**印刷表**系统性高约 2 点（例如 5 km 19:57 算得 49.9，
表上标 50；10 km 41:30 算得 49.8，表上约 46–47）。
两种口径都能用，但**不能混用**：本项目全程用公式口径，
所以下面的配速与网上按印刷表算的会有几秒差异。判断标准是**内部自洽**——
等价成绩必须能还原回锚点（`_selftest` 里有往返检验）。

用法：
    python -m core.paces --anchor 10k=41:30          # 用近期 10 km 成绩
    python -m core.paces --anchor 5k=19:45
    python -m core.paces --anchor 10000=2490         # 也支持秒
"""

from __future__ import annotations

import argparse
import math

# 强度区：(名称, 占 VO2max 的百分比下限, 上限, 典型单段时长 min, 说明)
#
# **注意不要再乘 %Max(T)**：Daniels 的 %Max(T) 只用于「比赛成绩 ↔ VO2max」的换算；
# 各强度区直接按「占 VO2max 的百分比」定速度。早期版本错误地把 %Max(5 min) 也乘进去，
# 而该公式在 t<11 min 时会给出 >1 的值（实测 t=5 → 1.09），
# 结果 I 配速被算成 3:35/km（比 5K 配速还快 30 s），R 配速 3:06/km——明显失真。
ZONES = (
    ("E", 0.59, 0.74, 60.0, "轻松跑：能对话，用于堆积有氧基础"),
    ("M", 0.75, 0.84, 150.0, "马拉松配速：比赛专项耐力"),
    ("T", 0.83, 0.88, 40.0, "阈值：约 20–40 min 可维持，抬 LT2"),
    ("I", 0.97, 1.00, 5.0, "间歇：约 3–5 min 一段，≈5K 配速，抬 VO2max"),
    ("R", 1.05, 1.10, 2.0, "重复跑：约 1–2 min 一段，抬速度上限与跑步经济性"),
)

# 常见距离（米），用于等价换算
DISTANCES = {"1k": 1000, "3k": 3000, "5k": 5000, "10k": 10000,
             "half": 21097, "marathon": 42195}


def vo2_at_speed(v_m_per_min: float) -> float:
    """Daniels/Gilbert 跑步耗氧方程。v: m/min。"""
    return -4.60 + 0.182258 * v_m_per_min + 0.000104 * v_m_per_min ** 2


def pct_max(duration_min: float) -> float:
    """给定持续时长能维持的最大 VO2 百分比（Daniels 的 %Max(T)）。"""
    t = max(duration_min, 0.5)
    return (0.8 + 0.1894393 * math.exp(-0.012778 * t)
            + 0.2989558 * math.exp(-0.1932605 * t))


def vdot_from_race(distance_m: float, time_s: float) -> float:
    """由锚点成绩反解 VDOT。

    >>> round(vdot_from_race(10000, 41 * 60 + 30), 1)
    49.8
    """
    if distance_m <= 0 or time_s <= 0:
        raise ValueError("距离与时间必须为正")
    v = distance_m / (time_s / 60.0)          # m/min
    return vo2_at_speed(v) / pct_max(time_s / 60.0)


def _solve_speed(target_vo2: float) -> float:
    """解 VO2(v) = target_vo2 中的 v（m/min）。VO2(v) 在 v>0 上单调增，二分法稳定。"""
    lo, hi = 60.0, 400.0                      # ≈16:40/km ~ 2:30/km，覆盖全部人类
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if vo2_at_speed(mid) < target_vo2:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _speed_for_pct(vdot: float, pct: float) -> float:
    """强度区速度：直接按「占 VO2max 的百分比」（**不乘 %Max**，见 ZONES 注释）。"""
    return _solve_speed(pct * vdot)


def pace_from_speed(v_m_per_min: float) -> float:
    """m/min → 分/公里。"""
    return 1000.0 / v_m_per_min


def fmt_pace(p_min_per_km: float) -> str:
    sec = int(round(p_min_per_km * 60))
    return f"{sec // 60}:{sec % 60:02d}"


def pace_table(vdot: float) -> list[dict]:
    """各强度区的配速区间（慢端 / 快端）。"""
    out = []
    for name, lo, hi, dur, desc in ZONES:
        v_slow = _speed_for_pct(vdot, lo)          # 百分比低 = 慢
        v_fast = _speed_for_pct(vdot, hi)
        out.append({
            "zone": name, "pct": f"{lo*100:.0f}-{hi*100:.0f}%",
            "pace_slow": fmt_pace(pace_from_speed(v_slow)),
            "pace_fast": fmt_pace(pace_from_speed(v_fast)),
            "pace_slow_min": round(pace_from_speed(v_slow), 3),
            "pace_fast_min": round(pace_from_speed(v_fast), 3),
            "desc": desc,
        })
    return out


def prescriptions(vdot: float) -> dict:
    """给出几套可直接执行的课，覆盖「抬速度上限」最需要的两种刺激。

    这些是骨架，不是最终处方：具体组数要按当周负荷预算和运动员状态调。
    """
    t = {r["zone"]: r for r in pace_table(vdot)}
    return {
        "I_间歇": {
            "reps": "5–6 × 1000 m",
            "pace": f"{t['I']['pace_fast']}–{t['I']['pace_slow']} /km",
            "recovery": "慢跑 90 s 或 400 m",
            "why": "接近 VO2max，抬最大摄氧量；比「跑 75 min RPE 8」可执行得多",
        },
        "R_重复": {
            "reps": "8–10 × 400 m",
            "pace": f"{t['R']['pace_fast']}–{t['R']['pace_slow']} /km",
            "recovery": "慢跑 200 m 或 60–90 s",
            "why": "抬速度上限与跑步经济性，直接对「卡在某个配速」起作用",
        },
        "T_阈值": {
            "reps": "3 × 8 min 或 20–25 min 连续",
            "pace": f"{t['T']['pace_fast']}–{t['T']['pace_slow']} /km",
            "recovery": "组间 2 min 慢跑",
            "why": "抬 LT2；决定「能维持多久」",
        },
        "E_轻松": {
            "reps": "45–90 min 连续",
            "pace": f"{t['E']['pace_fast']}–{t['E']['pace_slow']} /km",
            "recovery": "—",
            "why": "真正轻松才能累积量；现在 85% 的跑量落在灰区，这一段几乎为空",
        },
    }


def analyse(distance_m: float, time_s: float) -> dict:
    vdot = vdot_from_race(distance_m, time_s)
    # 等价成绩（用于核对锚点是否可信）
    equivalents = {}
    for label, dm in DISTANCES.items():
        # Riegel 做初值，然后自洽迭代：t ← dm / v(vdot, t)
        pred = time_s * (dm / distance_m) ** 1.06
        for _ in range(40):
            v_m = _solve_v_for_vdot_time(vdot, pred / 60.0)
            pred = dm / v_m * 60.0
        equivalents[label] = _fmt_time(pred)
    return {
        "available": True,
        "vdot": round(vdot, 1),
        "anchor": {"distance_m": distance_m, "time": _fmt_time(time_s)},
        "paces": pace_table(vdot),
        "equivalents": equivalents,
        "prescriptions": prescriptions(vdot),
    }


def _solve_v_for_vdot_time(vdot: float, duration_min: float) -> float:
    """解 VO2(v) = VDOT · %Max(T)：**该时长下能跑出的最好表现**对应的速度。

    这里必须乘 %Max(T)——它描述"这个时长能维持 VO2max 的百分之几"，
    只用于比赛成绩 ↔ 能力的换算，不用于训练配速区。
    """
    return _solve_speed(vdot * pct_max(duration_min))


def _fmt_time(sec: float) -> str:
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h}:{m:02d}:{ss:02d}" if h else f"{m}:{ss:02d}"


def parse_anchor(text: str) -> tuple[float, float]:
    """解析 `10k=41:30` / `5k=19:45` / `10000=2490`。"""
    if "=" not in text:
        raise ValueError("锚点格式应为 距离=时间，例如 10k=41:30")
    dist_s, time_s = text.split("=", 1)
    d = dist_s.strip().lower()
    dm = DISTANCES.get(d)
    if dm is None:
        try:
            dm = float(d)
        except ValueError as e:
            raise ValueError(f"无法识别距离 {dist_s!r}；可用 {list(DISTANCES)} 或米数") from e
    parts = time_s.strip().split(":")
    if len(parts) == 2:
        sec = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        sec = float(time_s)
    if sec <= 0:
        raise ValueError("时间必须为正")
    return dm, sec


def _selftest() -> None:
    # 1) 往返自洽：由成绩算 VDOT，再由 VDOT 反解该距离的"最好表现"，
    #    必须还原回原时间。这是比"对上印刷表"更可靠的正确性检验。
    for dm, sec in ((5000, 19 * 60 + 57), (10000, 41 * 60 + 30), (21097, 95 * 60)):
        vd = vdot_from_race(dm, sec)
        v = _solve_v_for_vdot_time(vd, sec / 60.0)
        back = dm / v * 60.0
        assert abs(back - sec) < 3.0, (dm, sec, back)
    v = vdot_from_race(10000, 41 * 60 + 30)
    # 公式口径的量级检查（不依赖印刷表的具体数字）
    assert 45.0 < v < 55.0, v
    # 单调性：Vdot 越高，所有配速越快
    a = pace_table(40.0)
    b = pace_table(50.0)
    for x, y in zip(a, b):
        assert y["pace_slow_min"] < x["pace_slow_min"], (x["zone"], x, y)
    # 区间内快端 < 慢端（配速数值更小 = 更快）
    for r in pace_table(45.0):
        assert r["pace_fast_min"] < r["pace_slow_min"] + 0.01, r
    # 区间的相对快慢：E > M > T > I > R（配速数值递减）
    seq = [r["pace_slow_min"] for r in pace_table(45.0)]
    assert all(a2 > b2 for a2, b2 in zip(seq, seq[1:])), seq
    # 解析
    assert parse_anchor("10k=41:30") == (10000.0, 2490.0)
    assert parse_anchor("5k=19:45") == (5000.0, 1185.0)
    print("paces selftest OK")
    t = pace_table(v)
    print("  VDOT", round(v, 1), "：", "  ".join(
        f"{r['zone']} {r['pace_fast']}–{r['pace_slow']}" for r in t))


# ─────────────────── 锚点持久化（用 meta 表，不动 schema） ───────────────────

META_KEY = "pace_anchor"


def save_anchor(conn, distance_m: float, time_s: float, source: str = "",
                effort_note: str = "", estimate: dict | None = None,
                extra: dict | None = None, is_maximal: bool | None = None) -> dict:
    """把锚点写进 `meta`（key='pace_anchor'），避免改 v1.7 的 DDL。

    `effort_note` 记录「这场是不是全力」——它决定这个锚点是**点估计**还是**下界**，
    进而决定配速是"可用"还是"偏保守"。`is_maximal` 可显式覆盖（由
    `reanchor` 依据 HR 证据判断时用）。
    `estimate` 若给出（`estimate_from_history` 的结果），用它作为**点估计**，
    单场成绩保留为下界证据。
    """
    import json
    info = {
        "distance_m": float(distance_m),
        "time_s": float(time_s),
        "time": _fmt_time(time_s),
        "vdot": round(vdot_from_race(distance_m, time_s), 1),
        "source": source or "manual",
        "effort_note": effort_note or "",
        "is_maximal": (effort_note.strip() in ("", "maximal", "全力")
                       if is_maximal is None else bool(is_maximal)),
    }
    if estimate and estimate.get("available"):
        info["vdot_point"] = estimate["vdot_point"]
        info["vdot_range"] = [estimate["vdot_lo"], estimate["vdot_hi"]]
        info["estimate_source"] = "multi-run steady-state"
        info["estimate_n"] = estimate.get("n")
    if extra:
        info.update(extra)
    info["updated_at"] = __import__("datetime").datetime.now().astimezone().isoformat(
        timespec="seconds")
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (META_KEY, json.dumps(info, ensure_ascii=False)))
    conn.commit()
    return info


def load_anchor(conn) -> dict | None:
    """读回锚点；没有则返回 None（调用方必须能处理"无锚点"）。"""
    import json
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (META_KEY,)).fetchone()
    except Exception:  # noqa: BLE001
        return None
    if not row or not row[0]:
        return None
    try:
        info = json.loads(row[0])
    except ValueError:
        return None
    return info or None


def plan_paces(conn) -> dict | None:
    """给计划用的配速表：返回 {zone: (fast, slow)} 或 None。

    点估计优先（`vdot_point`），没有才退回单场锚点（`vdot`）。
    """
    info = load_anchor(conn)
    if not info:
        return None
    vdot = float(info.get("vdot_point") or info.get("vdot") or 0)
    if vdot <= 0:
        return None
    out = {r["zone"]: (r["pace_fast"], r["pace_slow"]) for r in pace_table(vdot)}
    out["_vdot"] = vdot
    out["_info"] = info
    return out


# ─────────────────── 把配速渲染进计划 ───────────────────

# 每个强度区的**可执行处方骨架**：组数 × 距离 @ 配速，含恢复。
# 没有它，计划只是「跑 75 min，RPE 8，structure=intervals」——不可执行。
WORKOUT_TEMPLATES = {
    "I": ("5–6 × 1000 m", "慢跑 90 s 或 400 m"),
    "T": ("3 × 8 min（或 20–25 min 连续）", "组间 2 min 慢跑"),
    "M": ("15–25 min 连续", "—"),
    "R": ("8–10 × 400 m", "慢跑 200 m 或 60–90 s"),
    "E": ("按 planned_min 连续", "—"),
    # 长跑：**以 E 为底**，末期可提 M。曾把 primary_long 映射成 M，
    # 结果 110 min 的长跑被写成「15–25 min 连续 @ M 配速」——既不可执行也会过载。
    "L": ("按 planned_min 连续（E 为底，最后 20–30 min 可提到 M）", "—"),
}

# 没有全力计时时，配速有 ±7 s/km 的不确定性——用**首组自适应**把它消掉，
# 比多做一个计时更省事，而且更贴近真实体感（见 docs/hypotheses.md H-011）。
CALIBRATION = {
    "I": "首组后：能说短句且 RPE≤7 → 下组快 3–5 s/km；姿势散或 RPE≥9 → 慢 5 s/km 或减一组",
    "R": "首组后：动作仍快而松 → 保持；出现跨步/落地重 → 慢 5 s/km",
    "T": "第 1 组后心率若 5 min 内回到 <70%HRR → 可略提 3 s/km；否则保持",
}

# `structure` 可能被 adapt_week 改写（例如「诊断=耐力短板：intervals→threshold」），
# 这时配速区必须跟着变，否则会出现「结构=threshold 但配速按 I 给」的自相矛盾。
STRUCTURE_TO_ZONE = {
    "intervals": "I",
    "threshold": "T",
    "temporary_stimulus": "R",
}


def zone_for(session: dict) -> str | None:
    """这条课该用哪个强度区：`structure` 优先，`slot` 兜底。"""
    st = (session.get("structure") or "").strip().lower()
    if st in STRUCTURE_TO_ZONE:
        return STRUCTURE_TO_ZONE[st]
    return session.get("pace_zone")


def render_workout(zone: str, paces: dict) -> dict | None:
    """给一个强度区，返回可直接执行的处方文本 + 配速 + 首组自校准规则。

    `L`（长跑）借用 `E` 的配速区间——两者是同一个速度带，只是时程更长。
    """
    if not paces:
        return None
    key = "E" if zone == "L" else zone
    if key not in paces:
        return None
    fast, slow = paces[key]
    reps, rec = WORKOUT_TEMPLATES.get(zone, ("—", "—"))
    cal = CALIBRATION.get(key)
    return {
        "zone": zone,
        "reps": reps,
        "pace": f"{fast}–{slow} /km",
        "recovery": rec,
        "calibration": cal,
        "text": (f"{reps} @ {fast}–{slow} /km" + (f"，{rec}" if rec != "—" else "")
                 + (f"｜{cal}" if cal else "")),
    }


def annotate_plan(days: dict, paces: dict | None) -> dict:
    """给计划里的跑步槽位补上 `target_pace` / `workout`。

    没有锚点（`paces is None`）时**原样标注「未设锚点」**，不塞编出来的配速。
    """
    out = {}
    for day, d in days.items():
        sess = []
        for s in d.get("sessions", []):
            s = dict(s)
            if s.get("sport_id") == "run":
                zone = zone_for(s)
                s["pace_zone"] = zone        # 把解析后的区写回，避免显示与处方打架
                if paces is None:
                    s["target_pace"] = None
                    s["workout"] = "（未设锚点：无法给出配速）"
                else:
                    w = render_workout(zone, paces) if zone else None
                    s["target_pace"] = w["pace"].split(" ")[0] if w else None
                    s["workout"] = w["text"] if w else None
            sess.append(s)
        out[day] = {**d, "sessions": sess}
    return out


# ───────────── 没有全力计时时的替代估计（多场稳态反解） ─────────────

# 稳态假设下的换算：%VO2R ≈ %HRR（ACSM），而
#   VO2_used = %VO2max · VDOT = %VO2R·(VDOT − 3.5) + 3.5
# 闭式解得
#   VDOT = (VO2_used − 3.5) / %HRR + 3.5
VO2_REST = 3.5


def vdot_from_steady(vo2_used: float, hhr: float) -> float:
    """由「稳态耗氧量 + %HRR」反解 VDOT（闭式，无需迭代）。"""
    if hhr <= 0:
        raise ValueError("%HRR 必须为正")
    return (vo2_used - VO2_REST) / hhr + VO2_REST


def estimate_from_history(conn, min_minutes: float = 20.0,
                          hhr_lo: float = 0.50, hhr_hi: float = 0.95) -> dict:
    """**没有全力计时**时的替代：用所有稳态有氧课反解 VDOT 的分布。

    三条限制（必须写进结论）：
      1. %HRR ≈ %VO2R 是近似式，本库实测存在约 2 个 VDOT 点的强度依赖偏差；
      2. 心率漂移会让长距离后段被误判为更用力 → 略**低估** VDOT（安全方向）；
      3. 只对稳态有氧课成立——间歇/比赛不能用（已按时长与 %HRR 过滤）。
    """
    import numpy as np
    import pandas as pd
    prof = conn.execute("SELECT hr_rest, hr_max FROM athlete_profile").fetchone()
    h0 = float(prof["hr_rest"]) if prof and prof["hr_rest"] else 50.0
    h1 = float(prof["hr_max"]) if prof and prof["hr_max"] else 194.0
    d = pd.read_sql_query("""
        SELECT substr(start_time,1,10) AS d, distance_km, duration_min, avg_hr
        FROM activities
        WHERE sport_id='run' AND distance_km >= 5 AND avg_hr IS NOT NULL
        ORDER BY start_time
    """, conn)
    if d.empty:
        return {"available": False, "reason": "没有跑步数据"}
    d["hhr"] = (d["avg_hr"] - h0) / (h1 - h0)
    d["v_min"] = d["distance_km"] * 1000.0 / d["duration_min"]     # m/min
    d["vo2"] = [vo2_at_speed(v) for v in d["v_min"]]
    d["vdot"] = [vdot_from_steady(o, h) for o, h in zip(d["vo2"], d["hhr"])]
    sub = d[(d["duration_min"] >= min_minutes)
            & (d["hhr"] > hhr_lo) & (d["hhr"] < hhr_hi)]
    if len(sub) < 20:
        return {"available": False, "reason": f"稳态样本不足（{len(sub)}）"}
    q = sub["vdot"].quantile([0.25, 0.5, 0.75]).to_dict()
    drift = None
    try:
        band = pd.cut(sub["hhr"], [hhr_lo, 0.65, 0.75, 0.85, hhr_hi])
        med = sub.groupby(band, observed=True)["vdot"].median()
        drift = float(med.iloc[-1] - med.iloc[0]) if len(med) >= 2 else None
    except Exception:  # noqa: BLE001
        drift = None
    return {
        "available": True, "n": int(len(sub)),
        "vdot_point": round(float(q[0.5]), 1),
        "vdot_lo": round(float(q[0.25]), 1),
        "vdot_hi": round(float(q[0.75]), 1),
        "sd": round(float(sub["vdot"].std()), 1),
        "intensity_bias": round(drift, 1) if drift is not None else None,
        "monthly": [{"month": m, "n": int(len(g)),
                     "vdot": round(float(g["vdot"].median()), 1)}
                    for m, g in sub.assign(m=sub["d"].str[:7]).groupby("m")],
        "note": ("用稳态课的 %HRR + 配速反解。%HRR≈%VO2R 是近似式，"
                 "存在约 2 个 VDOT 点的强度依赖偏差；心率漂移还会再低估一点。"
                 "所以只能当**区间**用。"),
    }


# ───────────── 用「已发生的成绩」当下界（性能证据） ─────────────

def best_performance(conn, min_km: float = 3.0, lookback_days: int = 365,
                     hr_frac: float = 0.98, avg_hr_frac: float = 0.85) -> dict | None:
    """找历史上最强的一次**接近全力**的跑步，用它的成绩反解 VDOT（下界）。

    为什么不能对任何训练跑用 `vdot_from_race`： Daniels 公式把输入当成
    该距离的**最好表现**。一场慢跑反解出的 VDOT 只是「至少这么弱」，
    真拿它定配速会把处方定得偏慢。所以这里要求 HR 证据显示「接近全力」：
    单场最高心率 ≥ `hr_frac`×档案 HRmax（默认 98%）。
    """
    prof = conn.execute("SELECT hr_max FROM athlete_profile WHERE id=1").fetchone()
    hr_max = float(prof["hr_max"]) if prof and prof["hr_max"] else None
    rows = conn.execute(
        "SELECT id, start_time, distance_km, duration_min, avg_hr, max_hr, rpe "
        "FROM activities WHERE source='garmin' AND sport_id='run' "
        "AND distance_km >= ? AND duration_min IS NOT NULL AND duration_min > 0 "
        "AND start_time >= date('now', ?)",
        (min_km, f"-{int(lookback_days)} days")).fetchall()
    best = None
    for r in rows:
        hr_ok = bool(hr_max and r["max_hr"] and r["max_hr"] >= hr_frac * hr_max)
        rpe_ok = bool(r["rpe"] and r["rpe"] >= 9)
        if not (hr_ok or rpe_ok):
            continue
        if hr_max and r["avg_hr"] and r["avg_hr"] < avg_hr_frac * hr_max:
            # 全程均值太低：要么 HR 记录前段缺失，要么不是全力——只当噪声排除
            continue
        dm = float(r["distance_km"]) * 1000.0
        sec = float(r["duration_min"]) * 60.0
        vd = vdot_from_race(dm, sec)
        if best is None or vd > best["vdot"]:
            best = {"activity_id": r["id"], "date": (r["start_time"] or "")[:10],
                    "distance_m": dm, "time_s": sec, "vdot": round(vd, 1),
                    "avg_hr": r["avg_hr"], "max_hr": r["max_hr"], "rpe": r["rpe"]}
    if not best:
        return None
    best["equivalents"] = analyse(best["distance_m"], best["time_s"])["equivalents"]
    return best


def reanchor(conn, save: bool = False, lookback_days: int = 365) -> dict:
    """把两个独立证据合成一个锚点：稳态反解（点估计，偏保守）+ 最好成绩（下界）。

    规则：`point = max(稳态中位, 成绩下界)`。
    理由：稳态反解依赖 %HRR≈%VO2R 的近似（本库实测强度依赖偏差约 −2.4 VDOT，
    漂移还会再低估），而一场真实跑出的成绩是**已经发生过的事实**，
    不能被一个近似模型推翻。两者若差得多，就把差值当不确定度报出来。
    """
    est = estimate_from_history(conn)
    perf = best_performance(conn, lookback_days=lookback_days)
    if not est.get("available") and not perf:
        return {"available": False, "reason": est.get("reason") or "没有可用证据"}

    est_point = est.get("vdot_point") if est.get("available") else None
    est_lo = est.get("vdot_lo") if est.get("available") else None
    est_hi = est.get("vdot_hi") if est.get("available") else None
    floor = perf["vdot"] if perf else None

    conflict = bool(floor is not None and est_hi is not None and floor > est_hi + 3.0)
    if floor is not None and est_point is not None:
        if conflict:
            # 证据冲突：单一成绩高出稳态区间上沿 >3 点时，不单点跳到成绩，
            # 取稳态上沿（仍比中位快，但不用一场可能 GPS 异常的比赛定全年配速）
            point = est_hi
            basis = "证据冲突 → 取稳态区间上沿（成绩下界仅作参考）"
        else:
            point = max(floor, est_point)
            basis = "max(成绩下界, 稳态中位)"
    else:
        point = floor if floor is not None else est_point
        basis = "成绩下界（无稳态样本）" if floor is not None else "稳态反解（无成绩证据）"

    # 区间：取两种证据的并集，但不假装知道得比证据更多
    los = [v for v in (floor, est_lo, point) if v is not None]
    his = [v for v in (floor, est_hi, point) if v is not None]
    lo, hi = round(min(los), 1), round(max(his), 1)

    # 等级：有全力成绩（RPE≥9 或 HR 打满）才算实测，否则仍是估计
    tier = 2 if (perf and (perf.get("rpe") or 0) >= 9) else 1
    spread = (round(floor - est_point, 1)
              if floor is not None and est_point is not None else None)
    out = {"available": True, "vdot_point": point, "vdot_lo": lo, "vdot_hi": hi,
           "floor": floor, "floor_source": perf, "estimate": est,
           "basis": basis, "tier": tier, "spread": spread,
           # 两个证据差 >3 个 VDOT 点 = 至少有一个不可信，不要悄悄平均掉
           "conflict": conflict}
    if save:
        if perf:
            dm, sec = perf["distance_m"], perf["time_s"]
            src = (f"{perf['date']} {perf['distance_m']/1000:.2f} km "
                   f"{_fmt_time(perf['time_s'])}（下界，HR {perf['avg_hr']}/{perf['max_hr']}）")
        else:
            dm, sec = 10000.0, 0.0
            src = "仅稳态反解"
        est2 = {"available": True, "vdot_point": point, "vdot_lo": lo, "vdot_hi": hi,
                "n": est.get("n") if est.get("available") else None}
        out["saved"] = save_anchor(
            conn, dm, sec, source=src, effort_note="非全力/训练跑 → 下界",
            estimate=est2, is_maximal=False,
            extra={"method": "steady-state + performance floor", "basis": basis,
                   "floor_vdot": floor, "tier": tier,
                   "evidence_conflict": out["conflict"]})
    return out


def _show(conn) -> None:
    info = load_anchor(conn)
    if not info:
        print("尚未设锚点。两种方式：")
        print("  1) 用一次成绩：  python -m core.paces --anchor 10k=41:30")
        print("  2) 用历史数据：  python -m core.paces --estimate")
        return
    vd = float(info.get("vdot_point") or info.get("vdot") or 0)
    print(f"锚点来源：{info.get('source') or '未注明'}")
    print(f"  证据成绩：{info.get('time')} / {float(info.get('distance_m', 0))/1000:.2f} km")
    if info.get("effort_note"):
        print(f"  力度说明：{info['effort_note']}")
    print(f"  VDOT 下界（该成绩）: {info.get('vdot')}"
          + ("  ← 非全力，只能当下界" if info.get("is_maximal") is False else ""))
    if info.get("vdot_point"):
        print(f"  VDOT 点估计: {info['vdot_point']}"
              f"（区间 {info.get('vdot_range')}，{info.get('estimate_source')}，"
              f"n={info.get('estimate_n')}）")
    print(f"\n按 VDOT {vd} 的训练配速：")

    for z in pace_table(vd):
        print(f"  {z['zone']:<2s} ({z['pct']:>8s})  {z['pace_fast']}–{z['pace_slow']} /km   {z['desc']}")
    print("\n本周处方预览：")

    for z in ("I", "R", "T"):
        w = render_workout(z, {r["zone"]: (r["pace_fast"], r["pace_slow"])
                               for r in pace_table(vd)})
        if w:
            print(f"  {z}: {w['text']}")


def _estimate_and_show(conn, save: bool) -> None:
    """展示/写入锚点。两个证据都列，合成规则写清楚。

    旧实现把 `4705 m / 1075.8 s / n=190` 写死在代码里——样本和成绩都会变，
    那样的锚点不可复现。现在全部由 `reanchor()` 从库里重新算。
    """
    res = reanchor(conn, save=save)
    if not res.get("available"):
        print(f"无法估计：{res.get('reason')}")
        return
    est = res["estimate"]
    if est.get("available"):
        print(f"① 稳态反解：n={est['n']}  VDOT 中位 {est['vdot_point']}"
              f"（IQR [{est['vdot_lo']}, {est['vdot_hi']}]，SD {est['sd']}）")
        if est.get("intensity_bias") is not None:
            print(f"   强度依赖偏差 {est['intensity_bias']:+.1f} 点"
                  "（%HRR≈%VO2R 是近似式，这条量化它的代价）")
        print("   月度中位：" + "  ".join(f"{m['month']}:{m['vdot']}" for m in est["monthly"]))
    else:
        print(f"① 稳态反解：不可用（{est.get('reason')}）")

    perf = res.get("floor_source")
    if perf:
        print(f"② 最好成绩（下界）：{perf['date']} {perf['distance_m']/1000:.2f} km "
              f"{_fmt_time(perf['time_s'])} → VDOT {perf['vdot']}"
              f"（HR {perf['avg_hr']}/{perf['max_hr']}，RPE {perf['rpe']}）")
        print("   等价成绩：" + "  ".join(f"{k} {v}" for k, v in perf["equivalents"].items()))
    else:
        print("② 最好成绩（下界）：没有符合「接近全力」条件的跑步")

    if res.get("spread") is not None:
        print(f"   两者相差 {res['spread']:+.1f} 个 VDOT 点"
              + ("：成绩下界高于稳态反解 → 稳态法在低估" if res["spread"] > 0 else ""))
    if res.get("conflict"):
        print("   [!] 证据冲突（>3 点）：单一成绩可能是 GPS/心率异常，也可能是稳态法低估。"
              "建议做一次 10 km 全力跑定案；在此之前 E/M 配速可用，I/R 不要照搬。")
    print(f"\n合成锚点：VDOT **{res['vdot_point']}**（区间 {res['vdot_lo']}–{res['vdot_hi']}，"
          f"规则：{res['basis']}，等级 T{res['tier']}）")
    if not save:
        print("\n（未写入。加 --save 才写进 meta['pace_anchor']）")
        return
    print(f"\n已写入 meta['pace_anchor']：VDOT 点估计 {res['saved']['vdot_point']}")



def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m core.paces",
        description="训练配速处方：由锚点成绩反解 VDOT，输出 E/M/T/I/R 五区配速",
        epilog="不带参数时只跑自检，不访问数据库。")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--anchor", help="设锚点成绩，如 10k=41:30 / 5k=19:45 / 42195=3:00:00")
    g.add_argument("--estimate", action="store_true",
                   help="用历史稳态跑反解 VDOT（不需要全力计时）")
    g.add_argument("--show", action="store_true", help="查看当前锚点与配速")
    g.add_argument("--clear", action="store_true", help="删除锚点")
    ap.add_argument("--note", default="", help="力度说明，如「非全力，八成力」")
    ap.add_argument("--source", default="", help="来源标注，如「2026-11-03 4.7km 比赛」")
    ap.add_argument("--save", action="store_true", help="配合 --estimate：写入数据库")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写库")
    args = ap.parse_args(argv)

    if not any((args.anchor, args.estimate, args.show, args.clear)):
        _selftest()
        return 0

    # `--anchor ... --dry-run` 只做换算，**不该碰数据库**（连打开都不需要）。
    # 这样它可以在一台没有 config.toml / 没有 db 的机器上跑。
    if args.anchor and args.dry_run:
        dm, sec = parse_anchor(args.anchor)
        vd = vdot_from_race(dm, sec)
        print(f"解析：{_fmt_time(sec)} / {dm/1000:.2f} km → VDOT {vd:.1f}（未写入）")
        for z in pace_table(vd):
            print(f"  {z['zone']:<2s} {z['pace_fast']}–{z['pace_slow']} /km")
        return 0

    from core import db as dbmod
    from core.config import load_config
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        if args.clear:
            conn.execute("DELETE FROM meta WHERE key=?", (META_KEY,))
            conn.commit()
            print("已删除锚点。计划里的跑步课会显示「未设锚点」。")
            return 0

        if args.show:
            _show(conn)
            return 0

        if args.estimate:
            _estimate_and_show(conn, save=args.save and not args.dry_run)
            return 0

        dm, sec = parse_anchor(args.anchor)
        info = save_anchor(conn, dm, sec, source=args.source or "命令行",
                          effort_note=args.note)
        print(f"已写入锚点：{info['time']} / {info['distance_m']/1000:.2f} km "
              f"→ VDOT {info['vdot']}"
              + ("（标记为全力）" if info["is_maximal"] else "（非全力 → 下界）"))
        _show(conn)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
