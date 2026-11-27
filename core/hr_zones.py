"""心率五区：以乳酸阈心率（LTHR / LT2）为锚，而不是以最大心率为锚。

为什么改（依据见 docs/hr_zones_lthr.md、docs/hr_zone_ml_charter.md）
------------------------------------------------------------------
`%HRmax` 的隐含假设是「阈值位置对所有人都一样」。实测文献里 LT2 落在
80–98% HRmax（412 名跑者 / 25 项研究，90% 区间宽约 35 bpm），所以同样是
「89% HRmax」，有人已经在阈值之上，有人还在阈值之下。心率本身不含
「乳酸 4 mmol」这个信息，因此**分区的尺度只能由外部锚点（LTHR 测试）确定**，
而分区的位置一旦由 LTHR 给定，个体差异就被吸收进锚点里。

本模块做的事
------------
1. 五区的边界由「锚点 × 百分比」算出：默认 `lthr`（Friel 跑步五区），
   也保留 `hrmax` 口径以便对比/回退；
2. 锚点缺失时用历史数据**估计**一个 LTHR（最佳 20 分钟心率窗口），
   并把 `provisional=True` 一路带到输出里——估计值不当结论用；
3. 用公里分段把每次跑步的「区内时间占比」按**当前模型**重算，
   写回 `activities.hr_zone_share`，强度域 `intensity_domain` 随之重判；
4. 提供 `python -m core.hr_zones` 的自检/迁移入口。

设计约定
--------
- 百分比放在 `config.toml` 的 `[hr_zones]`，改口径不用改代码；
- 表结构只追加列（`ALTER TABLE ADD COLUMN`），不动 `db/schema.sql` 的冻结 DDL；
- 估计值必须带来源字符串（`lthr_source`），不写「未知」；
- TRIMP 仍然用 Banister（HRmax/HRrest）——它是负荷的归一化，不是分区，
  换分区口径不应该悄悄改变历史负荷。
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime

MODELS = ("lthr", "hrmax")
DEFAULT_MODEL = "lthr"
# 完全没有锚点（新用户、没有 hr_max、没有分段）时的兜底 HRmax。
# 只在「让分区可用」的意义上成立，来源字符串会明确标注。
FALLBACK_HR_MAX = 190

# 五区下界（占锚点比例）。lthr = Friel《The Triathlete's Training Bible》跑步五区；
# hrmax = 传统 50/60/70/80/90% HRmax（旧口径，保留用于对比）。
MODEL_LOWER = {
    "lthr": (0.65, 0.85, 0.90, 0.95, 1.00),
    "hrmax": (0.50, 0.60, 0.70, 0.80, 0.90),
}
ANCHOR_NAME = {"lthr": "LTHR", "hrmax": "HRmax"}

ZONE_META = (
    ("b1", "Z1", "主动恢复", "热身 / 恢复跑 / 技术课；能完整对话"),
    ("b2", "Z2", "有氧耐力", "轻松有氧（Zone 2）；能完整成句"),
    ("b3", "Z3", "节奏 / 马拉松", "马拉松配速；只能说短句"),
    ("b4", "Z4", "阈值", "LT2 附近，20–40 min 可维持；呼吸重但可控"),
    ("b5", "Z5", "VO2max", "3–5 min 段落；说不出话"),
)

# 追加到 athlete_profile 的列。schema v1.7 的 DDL 冻结，只许 ADD COLUMN。
PROFILE_COLUMNS = (
    ("lthr", "INTEGER"),             # 乳酸阈心率（LT2 心率）
    ("lthr_source", "TEXT"),         # 实测 / 估计（含方法与日期）
    ("hr_zones_model", "TEXT"),      # lthr | hrmax
    ("hr_zones_updated_at", "TEXT"),
)

# 追加到 activities 的列：按当前模型重算的区内时间占比（b1..b5，0–1）
ACTIVITY_COLUMNS = (
    ("hr_zone_share", "TEXT"),
    ("hr_zone_model", "TEXT"),
)


# ───────────────────────── 建列 / 读档案 ─────────────────────────

def ensure_columns(conn) -> None:
    """幂等追加 LTHR 相关列。"""
    for table, cols in (("athlete_profile", PROFILE_COLUMNS),
                        ("activities", ACTIVITY_COLUMNS)):
        try:
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        except Exception:  # noqa: BLE001
            continue
        if not have:
            continue
        for name, ddl in cols:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def profile(conn) -> dict:
    try:
        row = conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone()
    except Exception:  # noqa: BLE001
        return {}
    return dict(row) if row else {}


def _cfg_zones(cfg: dict | None) -> dict:
    return (cfg or {}).get("hr_zones") or {}


def _lower_table(cfg: dict | None) -> dict[str, tuple]:
    z = _cfg_zones(cfg)
    out = {}
    for model in MODELS:
        vals = z.get(f"{model}_lower") or MODEL_LOWER[model]
        out[model] = tuple(float(v) for v in vals)
    return out


def bounds(conn, cfg: dict | None = None) -> dict:
    """当前口径下的五区边界。

    返回
    ----
    {"model","anchor","anchor_source","provisional",
     "lower": [...], "edges": {"b1_low":...,"b5_low":...}, "zones": [...]}

    没有锚点时抛 ValueError——分区不能用「猜一个 HRmax」兜底，
    调用方必须显式处理（CLI 会给估计值并标注 provisional）。
    """
    prof = profile(conn)
    z = _cfg_zones(cfg)
    model = (prof.get("hr_zones_model") or z.get("model") or DEFAULT_MODEL).strip()
    if model not in MODEL_LOWER:
        model = DEFAULT_MODEL

    provisional = False
    if model == "lthr":
        anchor = prof.get("lthr")
        source = prof.get("lthr_source") or "unknown"
        # 「估计值」是来源属性，不是一次性的：写库之后仍然要报警，
        # 否则下一次看档案就分不清 181 是实测还是猜的。
        provisional = source.startswith("estimated")
        if not anchor:
            est = estimate_lthr(conn, hr_max=prof.get("hr_max"), cfg=cfg)
            anchor, source, provisional = est["lthr"], est["source"], True
    else:
        anchor = prof.get("hr_max")
        source = prof.get("hr_max_source") or "unknown"

    if not anchor:
        raise ValueError("缺少锚点：需要先设置 LTHR（或切到 hrmax 且填 hr_max）")

    lower = _lower_table(cfg)[model]
    zones = []
    for (key, label, name, desc), pct in zip(ZONE_META, lower):
        zones.append({"key": key, "label": label, "name": name, "desc": desc,
                      "pct": pct, "bpm": int(round(anchor * pct))})
    edges = {f"b{i + 1}_low": z_["bpm"] for i, z_ in enumerate(zones)}
    return {"model": model, "anchor": int(anchor), "anchor_source": source,
            "provisional": provisional, "lower": list(lower),
            "edges": edges, "zones": zones}


# ───────────────────────── 估计 LTHR ─────────────────────────

def _best_20min_windows(conn, source: str = "garmin", window_s: float = 1200.0
                        ) -> list[dict]:
    """每场跑步的「最佳 20 分钟心率」窗口（按公里分段加权平均）。

    只是一段**能维持 20 min 的心率**，不等于阈值——所以它只作为估计材料，
    取最高的几场是一致的（10 km 比赛/节奏跑），单场最小值没有意义。
    """
    acts = conn.execute(
        "SELECT id, start_time FROM activities WHERE source=? AND sport_id LIKE '%run%' "
        "AND distance_km >= 5", (source,)).fetchall()
    out = []
    for a in acts:
        sp = conn.execute(
            "SELECT avg_hr, duration_s FROM activity_split_detail WHERE activity_id=? "
            "AND split_type='km' AND avg_hr IS NOT NULL AND duration_s IS NOT NULL "
            "ORDER BY seq", (a["id"],)).fetchall()
        if len(sp) < 4:
            continue
        best = 0.0
        for i in range(len(sp)):
            tot = hr = 0.0
            for j in range(i, len(sp)):
                d = sp[j]["duration_s"]
                if tot + d >= window_s:
                    take = window_s - tot
                    tot += take
                    hr += sp[j]["avg_hr"] * take
                    break
                tot += d
                hr += sp[j]["avg_hr"] * d
            if tot >= window_s - 10 and tot > 0:
                best = max(best, hr / tot)
        if best:
            out.append({"activity_id": a["id"], "date": (a["start_time"] or "")[:10],
                        "hr": round(best, 1)})
    return out


def estimate_lthr(conn, hr_max: int | None = None, cfg: dict | None = None,
                  top_n: int | None = None, source: str | None = None) -> dict:
    """从历史数据估计 LTHR（临时锚点，必须被 30 min TT 替换）。

    方法：取每场跑步的最佳 20 分钟均心率，按高低排序，取前 `top_n` 场的均值
    再减 1 bpm（10 km 配速约在 LT2 之上 2–4 bpm，窗口尾部还含冲刺）。
    夹在 [0.85, 0.95] × HRmax 之间；窗口不足时退回 0.89 × HRmax。
    """
    z = _cfg_zones(cfg)
    source = source or (cfg or {}).get("source", {}).get("active", "garmin")
    top_n = int(top_n or z.get("estimate_top_n") or 3)
    wins = sorted(_best_20min_windows(conn, source=source),
                  key=lambda w: -w["hr"])
    if wins:
        top = wins[:top_n]
        raw = statistics.mean(w["hr"] for w in top) - 1.0
        lthr = int(round(raw))
        src = ("estimated:best20min(top%d: %s)" %
               (len(top), ",".join(w["date"] for w in top)))
        detail = top
    else:
        ratio = float(z.get("lthr_from_hrmax") or 0.89)
        hm = hr_max or FALLBACK_HR_MAX
        lthr = int(round(hm * ratio))
        src = (f"estimated:{ratio:.2f}*hr_max(no_splits)" if hr_max else
               f"estimated:{ratio:.2f}*assumed_hr_max{FALLBACK_HR_MAX}(no_data)")
        detail = []
        hr_max = hr_max or FALLBACK_HR_MAX

    clamp = None
    if hr_max:
        lo, hi = int(round(hr_max * 0.85)), int(round(hr_max * 0.95))
        if lthr < lo or lthr > hi:
            clamp = (lthr, lo, hi)
            lthr = min(max(lthr, lo), hi)
    return {"lthr": lthr, "source": src, "windows": detail, "clamp": clamp}


# ───────────────────────── 写入 / 重算 ─────────────────────────

def apply(conn, cfg: dict | None = None, lthr: int | None = None,
          model: str | None = None, source: str | None = None,
          recompute: bool = True) -> dict:
    """把（新）口径写进档案；可选按新边界重算历史活动的区内占比。

    - `lthr` 为 None 且模型是 lthr → 用历史估计并标注来源；
    - `source` 给了就当作实测来源（如 `field_test:30min_tt@2026-12-01`）。
    """
    ensure_columns(conn)
    prof = profile(conn)
    if not prof:
        raise ValueError("没有运动档案，先运行 python main.py profile init")
    model = (model or prof.get("hr_zones_model") or
             _cfg_zones(cfg).get("model") or DEFAULT_MODEL)
    if model not in MODEL_LOWER:
        raise ValueError(f"未知口径 {model!r}，可选 {MODELS}")

    provisional = False
    if model == "lthr":
        if lthr is None and not prof.get("lthr"):
            est = estimate_lthr(conn, hr_max=prof.get("hr_max"), cfg=cfg)
            lthr, source = est["lthr"], source or est["source"]
            provisional = True
        elif lthr is None:
            lthr = prof.get("lthr")
            source = source or prof.get("lthr_source")
        else:
            source = source or "manual"
        lthr = int(lthr)
    else:
        lthr = prof.get("lthr")
        source = prof.get("lthr_source")

    lower = _lower_table(cfg)[model]
    anchor = lthr if model == "lthr" else prof.get("hr_max")
    if not anchor:
        raise ValueError("缺少锚点：hrmax 口径需要先填 hr_max")
    edges = {f"b{i + 1}_low": int(round(anchor * pct)) for i, pct in enumerate(lower)}

    conn.execute(
        "UPDATE athlete_profile SET hr_zones=?, hr_zones_source=?, hr_zones_model=?, "
        "lthr=COALESCE(?, lthr), lthr_source=COALESCE(?, lthr_source), "
        "hr_zones_updated_at=? WHERE id=1",
        (json.dumps(edges, ensure_ascii=False), f"{model}_zones", model,
         lthr, source, _now()))
    conn.commit()

    out = {"model": model, "anchor": int(anchor), "lthr": lthr,
           "lthr_source": source, "edges": edges, "provisional": provisional}
    if recompute:
        out["recomputed"] = recompute_activities(conn, edges=edges, model=model)
    return out


def zone_index(hr: float | int | None, edges: dict) -> int | None:
    """心率落在第几区（0–4）。低于 b1 也算 Z1。"""
    if hr is None:
        return None
    lows = [edges.get(f"b{i}_low") for i in range(1, 6)]
    if any(v is None for v in lows):
        return None
    idx = 0
    for i, low in enumerate(lows):
        if hr >= low:
            idx = i
    return idx


def zone_share_from_splits(conn, activity_id: int, edges: dict) -> dict | None:
    """按公里分段算区内时间占比 {b1..b5}；没有分段返回 None。"""
    rows = conn.execute(
        "SELECT avg_hr, duration_s FROM activity_split_detail WHERE activity_id=? "
        "AND split_type='km' AND avg_hr IS NOT NULL AND duration_s IS NOT NULL "
        "ORDER BY seq", (activity_id,)).fetchall()
    if not rows:
        return None
    mins = [0.0] * 5
    for r in rows:
        i = zone_index(r["avg_hr"], edges)
        if i is None:
            continue
        mins[i] += float(r["duration_s"])
    total = sum(mins)
    if total <= 0:
        return None
    return {f"b{i + 1}": round(v / total, 4) for i, v in enumerate(mins)}


def _is_run_family(conn, activity_id: int) -> bool:
    """只有跑步族用这套五区。骑行/攀岩/力量的心率-阈值关系不同（Friel 另有骑行区），
    拿跑步的百分比去套会把它们的强度域算错。缺注册表时按跑步处理（兼容测试/最小库）。"""
    try:
        row = conn.execute(
            "SELECT s.family FROM activities a LEFT JOIN sport_registry s "
            "ON s.sport_id=a.sport_id WHERE a.id=?", (activity_id,)).fetchone()
    except Exception:  # noqa: BLE001
        return True
    family = row[0] if row else None
    return family in (None, "run_family")


def recompute_activity(conn, activity_id: int, edges: dict, model: str) -> str | None:
    """重算单条活动的区内占比与强度域。返回新的 intensity_domain（无分段/非跑步为 None）。"""
    from .engine import intensity_domain
    if not _is_run_family(conn, activity_id):
        return None
    share = zone_share_from_splits(conn, activity_id, edges)
    if not share:
        return None
    domain = intensity_domain(hr_zones_pct=share)
    conn.execute(
        "UPDATE activities SET hr_zone_share=?, hr_zone_model=?, intensity_domain=?, "
        "updated_at=? WHERE id=?",
        (json.dumps(share, ensure_ascii=False), model, domain, _now(), activity_id))
    return domain


def recompute_activities(conn, edges: dict | None = None, model: str | None = None,
                         cfg: dict | None = None, source: str | None = None) -> dict:
    """按当前/给定边界重算所有有分段的活动。"""
    if edges is None or model is None:
        b = bounds(conn, cfg)
        edges, model = b["edges"], b["model"]
    src = source or (cfg or {}).get("source", {}).get("active", "garmin")
    rows = conn.execute(
        "SELECT a.id FROM activities a WHERE a.source=? AND EXISTS ("
        " SELECT 1 FROM activity_split_detail d WHERE d.activity_id=a.id AND d.split_type='km')",
        (src,)).fetchall()
    counts = {"low": 0, "moderate": 0, "high": 0, "skipped": 0}
    for r in rows:
        domain = recompute_activity(conn, r["id"], edges, model)
        if domain is None:
            counts["skipped"] += 1
        else:
            counts[domain] = counts.get(domain, 0) + 1
    conn.commit()
    counts["total"] = len(rows)
    return counts


# ───────────────────────── 展示 / 自检 ─────────────────────────

def lthr_pace_check(conn, cfg: dict | None = None, edges: dict | None = None) -> dict | None:
    """用 VDOT 的 T 配速反查：T 配速下的实测心率中位数与 Z4 下界差多少。

    这是**外部一致性检查**：LTHR 的定义就是「能维持约 1 小时的最高心率」，
    而 VDOT 的 T 配速是「约 1 小时可维持的配速」。两者若差 10 bpm 以上，
    说明锚点或配速锚点里至少有一个不准。
    """
    from . import paces
    try:
        plan = paces.plan_paces(conn)
    except Exception:  # noqa: BLE001
        return None
    if not plan or not plan.get("_vdot"):
        return None
    table = {r["zone"]: r for r in paces.pace_table(float(plan["_vdot"]))}
    t = table.get("T")
    if not t:
        return None
    fast, slow = t["pace_fast_min"], t["pace_slow_min"]
    edges = edges or bounds(conn, cfg)["edges"]
    lo, hi = fast - 0.10, slow + 0.10          # ±6 s/km 容差
    rows = conn.execute(
        "SELECT avg_hr, pace_min_km, duration_s FROM activity_split_detail "
        "WHERE split_type='km' AND avg_hr IS NOT NULL AND pace_min_km BETWEEN ? AND ?",
        (lo, hi)).fetchall()
    if len(rows) < 20:
        return None
    hrs = [r["avg_hr"] for r in rows]
    med = statistics.median(hrs)
    return {"n": len(rows), "median_hr": int(round(med)),
            "z4_low": edges.get("b4_low"),
            "delta": int(round(med - edges.get("b4_low", 0))),
            "pace": f"{t['pace_fast']}–{t['pace_slow']}"}


def render(conn, cfg: dict | None = None) -> str:
    b = bounds(conn, cfg)
    prof = profile(conn)
    L = [f"心率五区口径：**{b['model']}**（锚点 {ANCHOR_NAME[b['model']]} = "
         f"{b['anchor']} bpm，来源 `{b['anchor_source']}`）"]
    if b["provisional"]:
        L.append("> 注意：这个 LTHR 是**估计值**，只用于让分区可用。"
                 "做一次 30 min 全力 TT（取后 20 min 均心率）后执行 "
                 "`python main.py zones --set-lthr <实测值> --source field_test:30min_tt` 替换。")
    L += ["", "| 区 | 下界 bpm | 占锚点 | 语义 |", "|---|---|---|---|"]
    for z in b["zones"]:
        L.append(f"| {z['label']} {z['name']} | {z['bpm']} | {z['pct']*100:.0f}% | {z['desc']} |")
    nxt = []
    for i, z in enumerate(b["zones"]):
        nxt.append(f"{z['label']} {z['bpm']}–" if i < 4 else f"{z['label']} ≥{z['bpm']}")
    L += ["", "区间读法：" + "、".join(nxt), ""]

    chk = lthr_pace_check(conn, cfg, b["edges"])
    if chk:
        L.append(f"一致性检查：T 配速 {chk['pace']}/km 下的实测心率中位数 **{chk['median_hr']} bpm**"
                 f"（n={chk['n']} 个公里段），Z4 下界 {chk['z4_low']}，差 {chk['delta']:+d} bpm。"
                 + (" 在 ±5 bpm 内（通过）。" if abs(chk["delta"]) <= 5 else
                    " 超过 ±5 bpm，锚点之一需要复核（见 docs/hr_zones_lthr.md）。"))
    else:
        L.append("一致性检查：T 配速样本不足（需要 VDOT 锚点 + ≥20 个公里段），暂时跳过。")

    dist = zone_time_distribution(conn, b["edges"], cfg)
    if dist:
        L += ["", f"按公里分段累计（{dist['n']} 场跑步，{dist['total_h']} 小时）：",
              "| 区 | 小时 | 占比 |", "|---|---|---|"]
        for z in b["zones"]:
            L.append(f"| {z['label']} | {dist['hours'][z['key']]} | {dist['share_pct'][z['key']]}% |")
    return "\n".join(L)


def zone_time_distribution(conn, edges: dict, cfg: dict | None = None) -> dict | None:
    src = (cfg or {}).get("source", {}).get("active", "garmin")
    rows = conn.execute(
        "SELECT d.avg_hr, d.duration_s FROM activity_split_detail d "
        "JOIN activities a ON a.id=d.activity_id "
        "WHERE d.split_type='km' AND d.avg_hr IS NOT NULL AND d.duration_s IS NOT NULL "
        "AND a.source=? AND a.sport_id LIKE '%run%'", (src,)).fetchall()
    if not rows:
        return None
    mins = [0.0] * 5
    for r in rows:
        i = zone_index(r["avg_hr"], edges)
        if i is not None:
            mins[i] += float(r["duration_s"]) / 60.0
    total = sum(mins)
    if total <= 0:
        return None
    n = conn.execute(
        "SELECT COUNT(*) FROM activities a WHERE a.source=? AND a.sport_id LIKE '%run%' "
        "AND EXISTS(SELECT 1 FROM activity_split_detail d WHERE d.activity_id=a.id "
        "AND d.split_type='km')", (src,)).fetchone()[0]
    return {"n": n, "total_h": round(total / 60, 1),
            "hours": {f"b{i + 1}": round(v / 60, 1) for i, v in enumerate(mins)},
            "share_pct": {f"b{i + 1}": round(100 * v / total, 1) for i, v in enumerate(mins)}}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ───────────────────────── CLI ─────────────────────────

def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m core.hr_zones",
                                description="查看/迁移心率五区（乳酸阈口径）")
    p.add_argument("--model", choices=MODELS, help="切换口径（lthr / hrmax）")
    p.add_argument("--lthr", type=int, help="实测 LTHR（bpm）；不给则用历史估计")
    p.add_argument("--source", help="锚点来源字符串，如 field_test:30min_tt")
    p.add_argument("--apply", action="store_true", help="真正写库（否则只打印计划）")
    p.add_argument("--no-backfill", action="store_true", help="不重算历史活动的区内占比")
    p.add_argument("--estimate", action="store_true", help="打印 LTHR 估计明细")
    args = p.parse_args(argv)

    from .config import load_config
    from . import db as dbmod
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        ensure_columns(conn)
        if args.estimate:
            est = estimate_lthr(conn, hr_max=profile(conn).get("hr_max"), cfg=cfg)
            print(json.dumps(est, ensure_ascii=False, indent=2))
            return
        if not args.apply:
            print(render(conn, cfg))
            if args.lthr or args.model:
                print("\n（未加 --apply：以上仍是当前档案。加 --apply 才会写库并重算历史）")
            return
        res = apply(conn, cfg, lthr=args.lthr, model=args.model, source=args.source,
                    recompute=not args.no_backfill)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print()
        print(render(conn, cfg))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
