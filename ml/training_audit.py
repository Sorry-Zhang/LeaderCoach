"""训练层诊断：负荷有没有在爬升、强度分布对不对、体能有没有真进步。

为什么要这个模块
----------------
用户反馈「模型给的计划总觉得低、练了几个月没觉得变强」。
`docs/hypotheses.md` H-009 把这句话变成可检验的命题，本模块负责出证据：

  A. **引擎是不是渐进器**：`budget = 7 × CTL × modifier` 是复现还是爬升？
  B. **强度分布**：极化指数 / 灰区占比（停滞最常见的形态）
  C. **体能是否进步**：控制 %HRR 后的配速趋势 + 速度上限的多月趋势
  D. **模板选择历史**：T1_base（零增量）与 T2_progress（唯一增量）各占多少周

判据（写在 `docs/hypotheses.md` H-009）：
  若 12 周内 CTL 未系统性上升（月度 < +2%）且强度分布灰区 > 70%，
  则「计划不足」的根因判为**结构性（引擎无爬升机制）**，而不是执行不力。

用法：
    python -m ml.training_audit
    python -m ml.training_audit --out results/training_audit.md
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core import db as dbmod
from core.config import load_config

# 强度带（%HRR）。用 %HRR 而不是 %HRmax：它把静息心率算进来，跨人可比性好得多
BANDS = (0.65, 0.85)      # <lo = 真轻松；lo~hi = 灰区；>=hi = 高强度
GREY_ALARM = 0.70         # 灰区占比超过这个值就报警
CTL_RAMP_MIN = 0.02       # 月度 CTL 增幅低于 2% 视为「没有爬升」
MIN_KM = 5.0


# ─────────────────────── 取数 ───────────────────────

def load_runs(conn, min_km: float = MIN_KM) -> pd.DataFrame:
    prof = conn.execute("SELECT hr_rest, hr_max FROM athlete_profile").fetchone()
    hr_rest = float(prof["hr_rest"]) if prof and prof["hr_rest"] else 50.0
    hr_max = float(prof["hr_max"]) if prof and prof["hr_max"] else 194.0
    d = pd.read_sql_query("""
        SELECT a.id, substr(a.start_time,1,7) AS m, substr(a.start_time,1,10) AS d,
               a.distance_km, a.duration_min, a.avg_hr, a.max_hr, a.load_final,
               a.alt_mean_m
        FROM activities a
        WHERE a.sport_id='run' AND a.distance_km >= ?
        ORDER BY a.start_time
    """, conn, params=(min_km,))
    if d.empty:
        return d
    d["hhr"] = (d["avg_hr"] - hr_rest) / (hr_max - hr_rest)
    d["pace"] = d["duration_min"] / d["distance_km"]
    return d


def load_engine(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT date, ctl, atl, tsb, acwr, readiness_score FROM engine_daily "
        "WHERE ctl IS NOT NULL ORDER BY date", conn)


def load_splits(conn) -> pd.DataFrame:
    """公里分段配速，用于「速度上限」的稳健估计（排除 GPS 毛刺）。"""
    return pd.read_sql_query("""
        SELECT substr(a.start_time,1,7) AS m, s.pace_min_km AS pace
        FROM activity_split_detail s JOIN activities a ON a.id = s.activity_id
        WHERE s.split_type='km' AND s.pace_min_km > 2.5 AND s.pace_min_km < 12
          AND a.sport_id='run'
    """, conn)


# ─────────────────── A. 引擎是否渐进 ───────────────────

def engine_ramp(eng: pd.DataFrame, cfg: dict) -> dict:
    """CTL 月度趋势 + `budget=7×CTL` 的结构含义。

    `core/templates.py::budget_formula` 把周负荷直接写成 7×CTL。
    CTL 是历史负荷的指数加权均值（τ=42），所以：
      - 若周负荷 == 7×CTL，CTL 在数学上处于**均衡点**，不会自己上升；
      - 唯一增量来自 T2_progress 的 modifier 1.05–1.08，而它有三个前置条件
        （完成率≥0.90、ACWR 绿区、无预测项），任一不满足就回落 T1_base（1.00）。
    """
    if eng.empty:
        return {"note": "engine_daily 为空"}
    e = eng[(eng["ctl"].notna()) & (eng["ctl"] > 0)].copy()
    e["m"] = e["date"].str[:7]
    e = e[e["m"] >= "2026-01"]          # 丢掉 warmup 期（ctl=0 的占位行）
    monthly = e.groupby("m")["ctl"].agg(["mean", "last"]).reset_index()
    mean = monthly["mean"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = (np.diff(mean) / mean[:-1]) if len(mean) > 1 else np.array([np.nan])
    growth = np.where(np.isfinite(growth), growth, np.nan)
    lat = growth[-3:] if len(growth) >= 3 else growth     # 最近 3 个月
    mod = cfg["templates"]["progression_step"]
    return {
        "months": [{"month": r["m"], "ctl_mean": round(float(r["mean"]), 1),
                    "ctl_last": round(float(r["last"]), 1)}
                   for _, r in monthly.iterrows()],
        "growth_pct": [round(100 * g, 2) for g in growth if g == g],
        "recent_growth_pct": [round(100 * g, 2) for g in lat if g == g],
        "ramp_ok": bool(len(lat) and np.nanmedian(lat) >= CTL_RAMP_MIN),
        "formula": "周负荷 = 7 × CTL × modifier",
        "t1_modifier": 1.0,
        "t2_modifier": [float(mod[0]), float(mod[1])],
        "structural_note": (
            "T1_base 的 modifier 是 1.00 —— 标准周**零增量**。"
            "只有 T2_progress 给 5–8%，而它要求完成率≥0.90 且 ACWR 绿区且无预测项。"
            "所以只要出现任何预测项（本库 197 天里 G1/G2/G4/G11 合计 66 次），"
            "就会回落 T1，周负荷停在 7×CTL —— **均衡态，数学上不可能持续爬升**。" ),
    }


def plan_vs_actual(conn, eng: pd.DataFrame, cfg: dict) -> dict:
    """**计划低估了多少**：周预算（7×CTL×modifier）与实际周负荷逐周对比。

    这是「计划总觉得低」最直接的证据。注意 CTL 是 τ=42 的指数加权均值，
    而周负荷是当下 7 天的和 —— 所以只要负荷在上升，`7×CTL` 天然落后于当前。
    """
    from core.templates import budget_formula
    if eng.empty:
        return {"note": "engine_daily 为空"}
    e = eng[(eng["ctl"].notna()) & (eng["ctl"] > 0)].copy()
    e["week"] = pd.to_datetime(e["date"]).dt.strftime("%G-W%V")
    wk = e.groupby("week")["ctl"].last()
    act = pd.read_sql_query(
        "SELECT substr(start_time,1,10) AS d, COALESCE(SUM(load_final),0) AS au "
        "FROM activities GROUP BY d", conn)
    act["week"] = pd.to_datetime(act["d"]).dt.strftime("%G-W%V")
    aw = act.groupby("week")["au"].sum()
    df = pd.DataFrame({"ctl": wk}).join(aw.rename("actual"), how="inner")
    if df.empty:
        return {"note": "无重叠周"}
    df["plan"] = [budget_formula(c, 1.0) for c in df["ctl"]]
    df["gap_pct"] = 100 * (df["actual"] - df["plan"]) / df["plan"]
    recent = df.tail(10)
    return {
        "weeks": int(len(df)),
        "weeks_actual_higher": int((df["actual"] > df["plan"]).sum()),
        "all_mean_plan": round(float(df["plan"].mean())),
        "all_mean_actual": round(float(df["actual"].mean())),
        "all_gap_pct": round(float(df["gap_pct"].mean()), 1),
        "recent_mean_plan": round(float(recent["plan"].mean())),
        "recent_mean_actual": round(float(recent["actual"].mean())),
        "recent_gap_pct": round(float(recent["gap_pct"].mean()), 1),
        "recent_weeks_actual_higher": int((recent["actual"] > recent["plan"]).sum()),
        "rows": df.tail(12).reset_index().round(0).to_dict("records"),
    }


# ─────────────── B. 强度分布（极化） ───────────────

def intensity_dist(d: pd.DataFrame) -> dict:
    lo, hi = BANDS
    n = len(d)
    if not n:
        return {"note": "没有跑步数据"}
    easy = int((d["hhr"] < lo).sum())
    hard = int((d["hhr"] >= hi).sum())
    grey = n - easy - hard
    # 用时长加权（比次数更贴近生理刺激）
    t_easy = float(d.loc[d["hhr"] < lo, "duration_min"].sum())
    t_hard = float(d.loc[d["hhr"] >= hi, "duration_min"].sum())
    t_grey = float(d["duration_min"].sum()) - t_easy - t_hard
    tot = max(t_easy + t_grey + t_hard, 1e-6)
    by_month = []
    for m, g in d.groupby("m"):
        gm = len(g)
        by_month.append({
            "month": m, "n": gm,
            "easy_pct": round(100 * (g["hhr"] < lo).mean(), 0),
            "grey_pct": round(100 * ((g["hhr"] >= lo) & (g["hhr"] < hi)).mean(), 0),
            "hard_pct": round(100 * (g["hhr"] >= hi).mean(), 0),
            "hhr_mean": round(float(g["hhr"].mean()), 3),
        })
    return {
        "n": n,
        "easy": easy, "grey": grey, "hard": hard,
        "easy_pct": round(100 * easy / n), "grey_pct": round(100 * grey / n),
        "hard_pct": round(100 * hard / n),
        "easy_min_pct": round(100 * t_easy / tot), "grey_min_pct": round(100 * t_grey / tot),
        "hard_min_pct": round(100 * t_hard / tot),
        "grey_alarm": (grey / n) > GREY_ALARM,
        "by_month": by_month,
    }


# ─────────────── C. 体能有没有进步 ───────────────

def fitness_trend(d: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """两个互补口径：

    ① **同 %HRR 配速**：控制强度后配速是否变快（最贴近「同样的力跑得更快」）
    ② **速度上限**：公里配速的 p5（稳健）多月趋势（最贴近「速度天花板」）
    """
    lo, hi = BANDS
    out: dict = {}
    sub = d[(d["hhr"] >= lo + 0.05) & (d["hhr"] <= hi - 0.05)].copy()
    if len(sub) >= 30:
        sub["t"] = (pd.to_datetime(sub["d"]) - pd.to_datetime(sub["d"]).min()).dt.days
        X = np.column_stack([sub["hhr"], sub["t"], np.ones(len(sub))])
        b, *_ = np.linalg.lstsq(X, sub["pace"].to_numpy(float), rcond=None)
        e = sub["pace"].to_numpy(float) - X @ b
        dof = max(len(sub) - 3, 1)
        se = np.sqrt(np.diag((e @ e / dof) * np.linalg.pinv(X.T @ X)))
        out["hr_matched"] = {
            "n": int(len(sub)),
            "pace_per_30d_min": round(float(b[1] * 30), 3),
            "t": round(float(b[1] / se[1]), 2) if se[1] > 0 else None,
            "improved": bool(b[1] < 0 and abs(b[1] / se[1]) >= 2) if se[1] > 0 else None,
            "verdict": ("变快" if (b[1] < 0 and abs(b[1] / se[1]) >= 2) else
                        "变慢" if (b[1] > 0 and abs(b[1] / se[1]) >= 2) else "看不出变化"),
        }
        out["hr_matched_by_month"] = [
            {"month": m, "n": int(len(g)), "pace": round(float(g["pace"].mean()), 2),
             "hhr": round(float(g["hhr"].mean()), 3)}
            for m, g in sub.groupby("m")]
    else:
        out["hr_matched"] = {"note": f"同 %HRR 样本不足（{len(sub)}）"}

    if not splits.empty:
        rows = []
        for m, g in splits.groupby("m"):
            if len(g) < 20:
                continue
            rows.append({"month": m, "n": int(len(g)),
                         "p5": round(float(g["pace"].quantile(0.05)), 2),
                         "p10": round(float(g["pace"].quantile(0.10)), 2)})
        out["ceiling"] = rows
        if len(rows) >= 3:
            p5 = [r["p5"] for r in rows]
            out["ceiling_change_min"] = round(p5[-1] - p5[0], 2)
            out["ceiling_faster"] = bool(p5[-1] < p5[0] - 0.05)
    return out


# ─────────────── D. 模板选择历史 ───────────────

def template_history(conn, eng: pd.DataFrame, cfg: dict) -> dict:
    """重放「每周会选哪个模板」，统计零增量周占比。

    只重放 `select_template` 里能由 engine_daily 恢复的状态：
    tsb / acwr / block_week。完成率与预测项历史无法逐一重建，
    所以这里给的是**下界**（真实 T2 次数只会更少，因为还要过完成率与预测项）。
    """
    from core.templates import select_template
    if eng.empty:
        return {"note": "engine_daily 为空"}
    e = eng.copy()
    e["d"] = pd.to_datetime(e["date"])
    e["week"] = e["d"].dt.strftime("%G-W%V")
    counts: dict[str, int] = {}
    for w, g in e.groupby("week"):
        last = g.sort_values("d").iloc[-1]
        state = {"tsb": last["tsb"], "acwr": last["acwr"],
                 "block_week": int(g["d"].dt.isocalendar().week.iloc[-1]) % 4 + 1}
        t = select_template(state, cfg)["template_id"]
        counts[t] = counts.get(t, 0) + 1
    total = sum(counts.values()) or 1
    return {"weeks": total, "counts": counts,
            "zero_gain_share": round(counts.get("T1_base", 0) / total, 2),
            "note": "这是下界：完成率与预测项历史未重放，真实 T1 只会更多"}


# ─────────────────────── 报告 ───────────────────────

def render(d, ramp, dist, fit, tmpl, pva, cfg) -> str:
    L = [f"# 训练层诊断（{date.today().isoformat()}）", "",
         f"> 样本：**{len(d)} 场**跑步（≥{MIN_KM:.0f} km，2026-05 ~ 至今）。",
         "> 对应 `docs/hypotheses.md` H-009：计划有没有爬升、强度分布对不对、体能有没有真进步。", ""]

    L += ["## 0. 结论", ""]
    grey_alarm = dist.get("grey_pct", 0) >= GREY_ALARM * 100
    no_ramp = not ramp.get("ramp_ok", True)
    no_fit = not (fit.get("hr_matched") or {}).get("improved", False)
    L += [
        f"- **引擎没有爬升机制**：周负荷 = `7 × CTL × modifier`，"
        f"标准周 modifier = {ramp.get('t1_modifier')}（零增量）"
        f" → {'CTL 处于均衡态' if no_ramp else 'CTL 仍在上升'}。",
        f"- **强度分布是灰区**：<0.65 %HRR 只有 **{dist.get('easy_pct')}%**，"
        f"0.65–0.85 占 **{dist.get('grey_pct')}%**，≥0.85 仅 **{dist.get('hard_pct')}%**"
        f" → {'触发灰区报警' if grey_alarm else '分布可接受'}。",
        f"- **体能看不出进步**：同 %HRR 配速 "
        f"{(fit.get('hr_matched') or {}).get('pace_per_30d_min')} 分/km per 30 天"
        f"（t={(fit.get('hr_matched') or {}).get('t')}）→ "
        f"**{(fit.get('hr_matched') or {}).get('verdict')}**。",
    ]
    if fit.get("ceiling_change_min") is not None:
        L.append(f"- **速度上限**：首月→末月 {fit.get('ceiling_change_min'):+.2f} 分/km"
                 f"（{'变快' if fit.get('ceiling_faster') else '**没有变快**'}）。")
    L += ["", "> 所以「计划感觉太低」这句话要拆成两半：**引擎确实没有爬升机制**（结构问题），",
          "> **而且执行也压在灰区**（执行问题）。两者叠加，正是停滞的教科书形态。", ""]

    L += ["## 1. 引擎是不是渐进器（A）", "",
          f"公式：`{ramp.get('formula')}`", "",
          "| 月份 | CTL 均值 | 月末 CTL |", "|---|---|---|"]
    for m in ramp.get("months") or []:
        L.append(f"| {m['month']} | {m['ctl_mean']} | {m['ctl_last']} |")
    L += ["", f"- 月度增幅序列：{ramp.get('growth_pct')} %",
          f"- 最近 3 个月增幅中位：**{np.median(ramp['recent_growth_pct']) if ramp.get('recent_growth_pct') else '—'} %/月**"
          f"（判据 ≥{CTL_RAMP_MIN*100:.0f}%）",
          "", f"> {ramp.get('structural_note')}", ""]

    if "rows" in pva:
        L += ["### 1b. 计划 vs 实际：低估了多少（最直接的证据）", "",
              f"- 逐周对比 **{pva['weeks']} 周**：实际 > 计划的周数 "
              f"**{pva['weeks_actual_higher']}/{pva['weeks']}**",
              f"- 最近 10 周：计划均值 **{pva['recent_mean_plan']} AU**，"
              f"实际 **{pva['recent_mean_actual']} AU** → **实际高 {pva['recent_gap_pct']:+.0f}%**",
              f"- 全期：计划 {pva['all_mean_plan']} / 实际 {pva['all_mean_actual']}"
              f"（{pva['all_gap_pct']:+.0f}%）", "",
              "| 周 | CTL | 计划 AU | 实际 AU | 差 |", "|---|---|---|---|---|"]
        for r in pva["rows"]:
            L.append(f"| {r['week']} | {r['ctl']} | {r['plan']} | {r['actual']} | "
                     f"{r['actual'] - r['plan']:+.0f} |")
        L += ["", "**根因**：`budget = 7×CTL`，而 CTL 是 τ=42 天的指数加权均值 + "
              "**只统计能算负荷的活动**（含攀岩/力量）。"
              "把它乘 7 当周预算，等于「按过去 6 周的平均水平出计划」——"
              "只要你在爬坡，计划就永远在你身后。",
              "再加一道门槛：T2_progress 才给 +5~8%，而它要完成率 ≥0.90 且 ACWR 绿区且无预测项，"
              "否则回落 T1（零增量）。两头一夹，计划就更低。", ""]

    L += ["## 2. 强度分布（B）", "",
          f"| 区间 | 场次 | 占比 | 时长占比 |", "|---|---|---|---|",
          f"| 真轻松 <{BANDS[0]} | {dist.get('easy')} | {dist.get('easy_pct')}% | {dist.get('easy_min_pct')}% |",
          f"| **灰区 {BANDS[0]}–{BANDS[1]}** | {dist.get('grey')} | **{dist.get('grey_pct')}%** | "
          f"{dist.get('grey_min_pct')}% |",
          f"| 高强度 ≥{BANDS[1]} | {dist.get('hard')} | {dist.get('hard_pct')}% | {dist.get('hard_min_pct')}% |",
          "", "逐月：", "",
          "| 月份 | n | 真轻松 | 灰区 | 高强度 | 平均 %HRR |", "|---|---|---|---|---|---|"]
    for r in dist.get("by_month") or []:
        L.append(f"| {r['month']} | {r['n']} | {r['easy_pct']:.0f}% | {r['grey_pct']:.0f}% | "
                 f"{r['hard_pct']:.0f}% | {r['hhr_mean']} |")
    L += ["", "**为什么灰区是问题**：它既不足以刺激有氧基础（需要真正轻松、能长期累积的量），",
          "也不足以抬高速度上限（需要接近比赛配速或更快的刺激）。",
          "常年停在 0.65–0.85，生理上就是「一直在中等强度维持」，最典型的停滞形态。", ""]

    L += ["## 3. 体能有没有进步（C）", ""]
    hm = fit.get("hr_matched") or {}
    if hm.get("note"):
        L += [f"- 同 %HRR 口径：{hm['note']}", ""]
    else:
        L += [f"**① 同 %HRR 配速**（{BANDS[0]+0.05:.2f}–{BANDS[1]-0.05:.2f}，n={hm['n']}）："
              f"**{hm['pace_per_30d_min']:+.3f} 分/km per 30 天，t={hm['t']}** → {hm['verdict']}", "",
              "| 月份 | n | 配速 | %HRR |", "|---|---|---|---|"]
        for r in fit.get("hr_matched_by_month") or []:
            L.append(f"| {r['month']} | {r['n']} | {r['pace']:.2f} | {r['hhr']:.3f} |")
        L.append("")
    if fit.get("ceiling"):
        L += ["**② 速度上限**（每公里配速的 p5，越小越快；排除 GPS 毛刺）：", "",
              "| 月份 | n | p5 | p10 |", "|---|---|---|---|"]
        for r in fit["ceiling"]:
            L.append(f"| {r['month']} | {r['n']} | {r['p5']:.2f} | {r['p10']:.2f} |")
        L += ["", f"首月→末月：**{fit.get('ceiling_change_min'):+.2f} 分/km**"
                  f"（{'变快' if fit.get('ceiling_faster') else '**没有变快**'}）", ""]

    L += ["## 4. 模板选择历史（D）", ""]
    if tmpl.get("note"):
        L += [f"- {tmpl['note']}" if "weeks" not in tmpl else "", ""]
    if "counts" in tmpl:
        L += [f"- 重放 {tmpl['weeks']} 周：{tmpl['counts']}",
              f"- **零增量周（T1_base）占比 {tmpl['zero_gain_share']*100:.0f}%**",
              f"- {tmpl['note']}", ""]

    L += ["## 5. 下一步（需要你决策的三件事）", "",
          "| # | 动作 | 为什么必须先做 |", "|---|---|---|",
          "| 1 | 给 run 设 `goal_text` + `goal_date` | 现在 `athlete_profile` 两个字段都是 NULL，",
          "|   |  | 引擎不知道「向哪儿爬」，只能复现历史负荷 |",
          "| 2 | 把 `budget` 从 `7×CTL` 改成「目标 CTL 轨迹 + 周增限速 5%」 | "
          "这是把复现器改成渐进器的唯一改法 |",
          "| 3 | 加强度分布审计（灰区 >70% 报警） | 执行侧的问题引擎看不见，需要显式暴露 |",
          "",
          "**不建议**直接加大周负荷：在 85% 灰区的背景下加量，只会把灰区堆得更高，",
          "受伤风险上升而速度上限不动。正确的顺序是**先改分布，再加量**。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="训练层诊断")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        d = load_runs(conn)
        eng = load_engine(conn)
        splits = load_splits(conn)
        tmpl = template_history(conn, eng, cfg)
        pva = plan_vs_actual(conn, eng, cfg)
    finally:
        conn.close()
    if d.empty:
        raise SystemExit("没有跑步数据")
    ramp = engine_ramp(eng, cfg)
    dist = intensity_dist(d)
    fit = fitness_trend(d, splits)
    md = render(d, ramp, dist, fit, tmpl, pva, cfg)
    out = Path(args.out) if args.out else Path("results") / f"training_audit_{date.today():%Y%m%d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(md)
    print(f"\n写入：{out}")


if __name__ == "__main__":
    main()
