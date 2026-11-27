"""锚点校准等级：新用户先用人群先验，数据够了才逐级个性化。

为什么要做成「等级」而不是「自动学习」
--------------------------------------
这里没有机器学习模型：没有拟合参数、没有训练/验证切分、没有跨人迁移。
分区边界是**固定百分比常量**（见 `config.toml` 的 `[hr_zones]`），
数据唯一能做的是**锚定**这两个常量对应的绝对心率/配速：

- 心率锚点 θ_hr = LTHR
- 配速锚点 θ_pace = VDOT

这两件事的可识别性完全不同（`docs/hr_zone_ml_charter.md` §4.1）：

| 量 | 能不能从现有数据估出来 | 本模块的等级上限 |
|---|---|---|
| VDOT（配速锚点） | **能**。已有成绩就是能力的下界，稳态课可反解点估计 | T2（若有一次全力成绩） |
| LTHR（心率锚点） | **不能**。心率数据里没有「乳酸 4 mmol」这个信息 | T1（除非做 30 min TT） |
| 五区百分比 | **永远不估**。是训练学常量，不是个人参数 | 固定 |

等级定义
--------
- **T0 人群先验**：数据不足（没有分段 / 记录太少），用兜底锚点，
  输出必须写「未个性化」。新用户默认停在这里。
- **T1 历史估计**：样本够（≥`MIN_RUNS` 场有公里分段的跑步、跨度 ≥`MIN_SPAN_DAYS`
  天），由历史数据给出锚点与不确定度。锚点会随新数据缓慢更新。
- **T2 实测锚点**：用户做了现场测试（30 min TT / 全力比赛），
  锚点由测试输入，不再由历史数据推断。

升级只发生在**可识别性允许**的方向上：数据变多能让 T0→T1，
但**永远不会**让 LTHR 自动升到 T2——那必须由人做一次测试。

降级条件：换设备/换固件、连续 N 次「同配速心率残差」同号、或数据跨度倒退回
不足时，回到 T1/T0 并提示重测。
"""

from __future__ import annotations

MIN_RUNS = 10          # 有公里分段的跑步场次下限
MIN_SPAN_DAYS = 21     # 数据跨度下限（天）
RECALIBRATE_DAYS = 56  # 建议重测间隔（≈8 周）

TIERS = {
    0: ("T0", "人群先验", "未个性化：用兜底锚点，不能当作个人结论"),
    1: ("T1", "历史估计", "锚点来自历史数据，有不确定度"),
    2: ("T2", "实测锚点", "锚点由现场测试输入"),
}


def tier_name(t: int) -> str:
    tag, name, _ = TIERS.get(int(t), TIERS[0])
    return f"{tag} {name}"


# ───────────────────────── 数据充分性 ─────────────────────────

def run_sample(conn, source: str = "garmin") -> dict:
    row = conn.execute(
        "SELECT COUNT(DISTINCT a.id) AS n, MIN(a.start_time) AS first, "
        "MAX(a.start_time) AS last FROM activities a "
        "WHERE a.source=? AND a.sport_id='run' AND EXISTS("
        " SELECT 1 FROM activity_split_detail d WHERE d.activity_id=a.id AND d.split_type='km')",
        (source,)).fetchone()
    n = int(row["n"] or 0)
    span = 0
    if row["first"] and row["last"]:
        from datetime import date
        try:
            span = (date.fromisoformat(row["last"][:10]) -
                    date.fromisoformat(row["first"][:10])).days
        except ValueError:
            span = 0
    return {"n_runs": n, "span_days": span,
            "enough": n >= MIN_RUNS and span >= MIN_SPAN_DAYS}


# ───────────────────────── 心率锚点 ─────────────────────────

def hr_tier(conn, cfg: dict | None = None) -> dict:
    from . import hr_zones
    prof = hr_zones.profile(conn)
    src = (prof.get("lthr_source") or "").strip()
    sample = run_sample(conn, (cfg or {}).get("source", {}).get("active", "garmin"))
    measured = src.startswith(("field_test", "race", "tt", "measured"))
    if measured:
        tier = 2
    elif src.startswith("estimated:best20min") and sample["enough"]:
        tier = 1
    else:
        tier = 0
    if tier == 0:
        action = "先积累跑步分段数据（≥10 场、跨度 ≥3 周）；最好直接做一次 30 min 全力跑"
    elif tier == 1:
        action = ("LTHR 无法从心率数据识别：做一次 30 min 全力跑，取后 20 min 均心率，"
                  "用 `python main.py zones --apply --lthr <值> --source field_test:30min_tt` 写入")
    else:
        action = f"约每 {RECALIBRATE_DAYS} 天或负荷台阶变化后重测一次"
    return {"tier": tier, "tier_name": tier_name(tier), "source": src,
            "value": prof.get("lthr"), "model": prof.get("hr_zones_model"),
            "sample": sample, "next_action": action,
            "identifiable": False}


# ───────────────────────── 配速锚点 ─────────────────────────

def pace_tier(conn, cfg: dict | None = None) -> dict:
    from . import paces
    info = paces.load_anchor(conn)
    sample = run_sample(conn, (cfg or {}).get("source", {}).get("active", "garmin"))
    if not info:
        tier = 0
        value = None
    else:
        value = float(info.get("vdot_point") or info.get("vdot") or 0) or None
        if info.get("is_maximal") and not info.get("evidence_conflict"):
            tier = 2
        else:
            tier = 1
    if tier == 0:
        action = "导入至少 20 场跑步，或直接跑一次 10 km 全力（`python -m core.paces --anchor 10k=41:30 --note 全力`）"
    elif tier == 1:
        action = ("做一次 10 km 全力跑定案：现有成绩只能当下界，稳态反解有系统偏差 "
                  "（`python -m core.paces --anchor 10k=<成绩> --note 全力`）")
    else:
        action = f"约每 {RECALIBRATE_DAYS} 天或成绩明显变化后更新"
    return {"tier": tier, "tier_name": tier_name(tier), "value": value,
            "sample": sample, "next_action": action,
            "conflict": bool(info.get("evidence_conflict")) if info else False,
            "range": info.get("vdot_range") if info else None,
            "identifiable": True}


# ───────────────────────── 汇总 ─────────────────────────

def assess(conn, cfg: dict | None = None) -> dict:
    return {"hr": hr_tier(conn, cfg), "pace": pace_tier(conn, cfg)}


def render(conn, cfg: dict | None = None, compact: bool = False) -> str:
    a = assess(conn, cfg)
    hr, pc = a["hr"], a["pace"]
    L = [f"- 心率锚点 LTHR：{hr['tier_name']}"
         + (f"（{hr['value']} bpm，来源 `{hr['source']}`）" if hr["value"] else "") +
         f"；样本 {hr['sample']['n_runs']} 场 / {hr['sample']['span_days']} 天"
         + ("；**可识别性=否**（需现场测试）" if hr["tier"] < 2 else ""),
         f"- 配速锚点 VDOT：{pc['tier_name']}"
         + (f"（{pc['value']}，区间 {pc['range']}）" if pc["value"] else "")
         + ("；**证据冲突**" if pc["conflict"] else ""),
         f"- 五区百分比：固定常量（不随数据变化）"]
    if compact:
        L.append(f"- 下一步：心率 {hr['next_action']}；配速 {pc['next_action']}")
    else:
        L += ["", "| 锚点 | 等级 | 说明 | 下一步 |", "|---|---|---|---|",
              f"| LTHR | {hr['tier_name']} | {TIERS[hr['tier']][2]} | {hr['next_action']} |",
              f"| VDOT | {pc['tier_name']} | {TIERS[pc['tier']][2]} | {pc['next_action']} |"]
    return "\n".join(L)
