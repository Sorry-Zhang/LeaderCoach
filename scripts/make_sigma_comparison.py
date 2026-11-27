"""生成「LeaderCoach vs Sigma」对比图（2026-11-28 引擎更新后）。

两种输出：
  python -m scripts.make_sigma_comparison           # 五合一总览（results/）
  python -m scripts.make_sigma_comparison --split   # 拆成 5 张单图（assets/vs_sigma/，供 README）

数据来源全部可复现：
  - LeaderCoach：db/coach.db + meta['pace_anchor'] + athlete_profile
  - Sigma：docs/sigma_dynamic_verification.md §6.7/6.8 的实测记录（真机对账）

定位说明：README 用的单图面向「服务专业运动员」——只保留与训练决策有关的证据
（分区锚点、强度结构、配速区间、负荷数值、可审计性），删去消费级易用性、
内部文件路径等与专业训练无关的内容。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT_COMBINED = ROOT / "results" / "sigma_vs_leadercoach_20261128.png"
OUT_SPLIT = ROOT / "assets" / "vs_sigma"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUR = "#2a9d8f"
OUR_DARK = "#1d6f66"
SIGMA = "#e76f51"
GARMIN = "#8d99ae"
OLD = "#b0b0b0"
ZONE_COLORS = ["#4575b4", "#74add1", "#fee090", "#f46d43", "#d73027"]
ZONE_LABELS = ["Z1 恢复", "Z2 有氧", "Z3 节奏", "Z4 阈值", "Z5 VO2max"]

# ── Sigma 侧实测数据（真机对账，2026-11-22/25/26/27） ──
SIGMA_HRMAX, SIGMA_HRREST, SIGMA_LTHR = 192, 52, 169
SIGMA_METHODS = [
    ("Sigma · %最大心率（当前默认）", [125, 154, 169, 177, 192]),
    ("Sigma · %储备心率", [135, 156, 170, 185, 192]),
    ("Sigma · %乳酸阈心率（可切换）", [144, 161, 169, 179, 192]),
]
SESSIONS = [
    # 日期, 距离, 时长min, 均/最高HR, Sigma 等级, Sigma 恢复h, Garmin load
    ("11-26", 10.16, 47.47, (149, 166), "较小", 22, 118.9),
    ("11-25", 16.10, 69.26, (166, 197), "适中", 43, 386.2),
    ("11-22", 25.01, 107.14, (159, 185), "较大", 80, 373.2),
]

TITLES = {   # 总览版
    "zones": "① 分区口径：只有我们把「阈值」当锚点并让它进入下游",
    "dist": None,       # 带小时数，运行时格式化
    "vdot": "③ 配速锚点：与 Sigma 的差从 7.2 点收敛到 2.0 点，并给出区间",
    "load": "④ 负荷：我们给数值，Sigma 只给定性结论",
    "audit": "⑤ 可审计性对照（含对我们不利的一行）",
}
TITLES_PRO = {   # 面向专业运动员的单图
    "zones": "强度分区锚定在乳酸阈（LT2）上，而不是最大心率",
    "dist": "换锚点后，强度结构从「56% 在阈值以上」回到可解释的分布",
    "vdot": "配速锚点给区间，不给单点：VDOT 55.0 [51.0–58.6]",
    "load": "负荷给数值：同一堂课，厂商指标解释不了教练的判断",
    "audit": "专业训练决策需要可审计的模型",
}


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(ROOT / "db" / "coach.db"))
    c.row_factory = sqlite3.Row
    return c


def _zone_share(conn, edges, sport: str = "run") -> list[float]:
    rows = conn.execute(
        "SELECT d.avg_hr, d.duration_s FROM activity_split_detail d "
        "JOIN activities a ON a.id=d.activity_id "
        "WHERE d.split_type='km' AND d.avg_hr IS NOT NULL AND d.duration_s IS NOT NULL "
        "AND a.source='garmin' AND a.sport_id=?", (sport,)).fetchall()
    mins = [0.0] * 5
    for r in rows:
        hr = r["avg_hr"]
        idx = 0
        for i, low in enumerate(edges):
            if hr >= low:
                idx = i
        mins[idx] += float(r["duration_s"]) / 60.0
    total = sum(mins) or 1.0
    return [100 * m / total for m in mins], total / 60.0


def _oneline_bars(ax, y, lows, color_edge):
    """五区尺：`lows` 是每区的**下界**，最后一个区向右开放。"""
    edges = list(lows) + [203]
    for i in range(5):
        ax.add_patch(Rectangle((edges[i], y - 0.28), edges[i + 1] - edges[i], 0.56,
                               facecolor=ZONE_COLORS[i], edgecolor="white", lw=1.2, alpha=.9))
        if i:
            ax.text(edges[i] + 1.2, y, f"{edges[i]}", ha="left", va="center",
                    fontsize=8, color="black", fontweight="bold")
    ax.text(edges[0] + 1.5, y, f"≤{edges[1]}".rjust(5), ha="left", va="center",
            fontsize=7.4, color="white", fontweight="bold")
    ax.plot([lows[-1]], [y], marker="|", color=color_edge, ms=14, mew=2)


def panel_zones(ax, prof, title=None):
    our_lows = [round(prof["lthr"] * p) for p in (0.65, 0.85, 0.90, 0.95, 1.00)]
    rows = [("LeaderCoach · %乳酸阈心率（默认）", our_lows, OUR)]
    for name, uppers, col in [(n, b, SIGMA) for n, b in SIGMA_METHODS]:
        rows.append((name, [70] + uppers[:4], col))
    for i, (name, lows, col) in enumerate(rows):
        y = len(rows) - 1 - i
        _oneline_bars(ax, y, lows, col)
        ax.text(66, y + 0.36, name, fontsize=9.2, color=col, fontweight="bold")
    ax.axvline(prof["lthr"], color=OUR, ls="--", lw=1.2, alpha=.75)
    ax.axvline(SIGMA_LTHR, color=SIGMA, ls="--", lw=1.0, alpha=.55)
    ax.annotate("Sigma LTHR 169", (SIGMA_LTHR - 1.5, 3.72), color=SIGMA,
                fontsize=7.6, ha="right", va="center")
    ax.annotate(f"我们 LTHR {prof['lthr']}（估计）", (prof["lthr"] + 1.5, 3.72), color=OUR_DARK,
                fontsize=7.6, ha="left", va="center")
    ax.set_xlim(70, 205)
    ax.set_ylim(-0.9, 3.95)
    ax.set_yticks([])
    ax.set_xlabel("心率 bpm（数字 = 分区边界；Sigma 原表按上限给，已换算成同一套边界）")
    ax.set_title(title or TITLES["zones"], fontsize=11.5)
    ax.grid(axis="x", ls=":", alpha=.35)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)


def panel_distribution(ax, old, new, hours, title=None):
    x = np.arange(5)
    w = 0.38
    ax.bar(x - w / 2, old, w, label="旧：%HRmax（50/60/70/80/90）", color=OLD, edgecolor="white")
    ax.bar(x + w / 2, new, w, label="新：%LTHR（65/85/90/95/100）", color=OUR, edgecolor="white")
    for i, (a, b) in enumerate(zip(old, new)):
        ax.text(i - w / 2, a + 1.2, f"{a:.0f}%", ha="center", fontsize=7.5, color="#666")
        ax.text(i + w / 2, b + 1.2, f"{b:.0f}%", ha="center", fontsize=7.5, color=OUR_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(ZONE_LABELS, fontsize=8.5)
    ax.set_ylabel("跑步时间占比 %")
    ax.set_ylim(0, 60)
    ax.set_title(title or f"同一批 {hours:.0f} 小时跑步：分区换了，强度结构才说得通",
                 fontsize=11.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.annotate("旧口径把 56% 的时间判成 Z4+Z5\n（阈值以上不可持续）",
                xy=(3.18, 45.5), xytext=(0.02, 52), fontsize=8, color=SIGMA,
                arrowprops=dict(arrowstyle="->", color=SIGMA, lw=1, alpha=.8))
    ax.axhline(20, color="#999", ls=":", lw=1)
    ax.text(4.45, 21, "高质量课上限 20%", fontsize=7, color="#777", ha="right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_vdot(ax, anchor, title=None, note=True, xlabel=True):
    rows = [
        ("LeaderCoach 旧锚点\n(单场 10k 41:30)", 49.8, None, OLD),
        ("Sigma\n(各距离 PB 取最高)", 57.0, None, SIGMA),
        ("LeaderCoach 新锚点\n(稳态反解 + 成绩下界)", anchor["vdot_point"],
         anchor["vdot_range"], OUR),
        ("运动员目标 半马 1:20:00\n(等价 VDOT)", 58.4, None, "#555"),
    ]
    for i, (name, v, rng, col) in enumerate(rows):
        y = len(rows) - 1 - i
        if rng:
            ax.plot(rng, [y, y], color=col, lw=7, alpha=.30, solid_capstyle="round")
            ax.text(rng[0], y - 0.30, f"{rng[0]}", fontsize=7.5, color=col, ha="center")
            ax.text(rng[1], y - 0.30, f"{rng[1]}", fontsize=7.5, color=col, ha="center")
        ax.scatter([v], [y], s=95, color=col, zorder=3,
                   marker="D" if col == SIGMA else "o", edgecolor="white")
        ax.text(v, y + 0.24, f"{v}", fontsize=8.5, color=col, ha="center", fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=8.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(47, 62)
    ax.set_ylim(-0.55, 3.45)
    if xlabel:
        ax.set_xlabel("VDOT")
    ax.set_title(title or TITLES["vdot"], fontsize=11.5)
    if note:
        ax.text(0.5, -0.26, "灰带 = 证据区间 51.0–58.6（稳态反解 ∩ 成绩下界，冲突已标注）",
                transform=ax.transAxes, fontsize=7.2, color="#666", ha="center", va="top")
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)


def panel_load(ax, conn, profile_hr, title=None):
    names = [s[0] for s in SESSIONS]
    trimp, garmin = [], []
    for d, km, mins, (avg, mx), lvl, rec, gl in SESSIONS:
        row = conn.execute(
            "SELECT hr_trimp FROM activities WHERE start_time LIKE ?", (f"2026-{d}%",)).fetchone()
        val = row["hr_trimp"] if row and row["hr_trimp"] else None
        if not val:
            from core.engine import hr_trimp
            val = hr_trimp(mins, avg, profile_hr["hr_rest"], profile_hr["hr_max"])
        trimp.append(val)
        garmin.append(gl)
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, trimp, w, color=OUR, label="LeaderCoach Banister TRIMP（可复算）")
    ax.bar(x + w / 2, garmin, w, color=GARMIN, label="厂商负荷（EPOC 族）")
    for i, s in enumerate(SESSIONS):
        ax.text(i - w / 2, trimp[i] + 6, f"{trimp[i]:.0f}", ha="center", fontsize=8, color=OUR_DARK)
        ax.text(i + w / 2, garmin[i] + 6, f"{garmin[i]:.0f}", ha="center", fontsize=8, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s[0]} · {s[1]} km\nSigma：{s[4]} / {s[5]} h" for s in SESSIONS],
                       fontsize=8.3)
    ax.tick_params(axis="x", pad=6)
    ax.set_ylabel("负荷（AU）")
    ax.set_ylim(0, 430)
    ax.set_title(title or TITLES["load"], fontsize=11.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.annotate("厂商指标给 11-25/11-22 几乎同负荷（386 vs 373），\n解释不了「适中 vs 较大」；TRIMP（183 vs 246）能。",
                xy=(1.22, 372), xytext=(0.0, 322), fontsize=7.2, color="#666",
                bbox=dict(facecolor="white", alpha=.82, edgecolor="none", pad=2.5),
                arrowprops=dict(arrowstyle="->", color="#999", lw=.9))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


SCORECARD = [
    ("负荷 / 恢复给数值", "有（TRIMP、CTL/ATL/TSB、ACWR）", "无（只给定性等级 + 小时）"),
    ("公式与代码可复现", "有（开源 + `python -m` 可复算）", "无（服务端黑箱）"),
    ("分区锚点与校准等级", "LTHR/VDOT + T0–T2 校准", "三口径可切换，默认 %MaxHR"),
    ("不确定性区间", "有（VDOT 51–58.6、分区估计标注）", "无（单点结论）"),
    ("环境 / 海拔修正", "有（气压海拔 + 逐小时天气）", "未发现"),
    ("周期化 / 计划审计", "有（模板网格 + R1–R17 校验）", "未发现"),
    ("模型失效条件披露", "有（ML R²<0 明写、不可识别项标注）", "无"),
    ("自动化测试", "197 项", "无（外部无法验证）"),
    ("大众易用性", "需自己配置（CLI/MCP）", "开箱即用（优势项）"),
]
# 专业运动员定位：去掉消费级「易用性」行，保留与训练决策有关的审计项
SCORECARD_PRO = [r for r in SCORECARD if r[0] != "大众易用性"]


def panel_scorecard(ax, rows=None, title=None, subtitle=None):
    rows = rows or SCORECARD
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11.5, loc="left")
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.2, color="#666",
                va="bottom")
    data = [("维度", "LeaderCoach", "Sigma")] + rows
    tbl = ax.table(cellText=[list(r) for r in data],
                   colWidths=[0.28, 0.42, 0.30], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.95)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(fontweight="bold")
        elif col == 0:
            cell.set_facecolor("#fafafa")
        elif col == 1:
            cell.set_facecolor(OUR + "22")
        else:
            cell.set_facecolor(SIGMA + "14")


def _collect(conn):
    prof = dict(conn.execute("SELECT * FROM athlete_profile WHERE id=1").fetchone())
    lthr = prof["lthr"]
    new_edges = [round(lthr * p) for p in (0.65, 0.85, 0.90, 0.95, 1.00)]
    old_edges = [97, 116, 136, 155, 175]
    new_share, hours = _zone_share(conn, new_edges)
    old_share, _ = _zone_share(conn, old_edges)
    anchor = json.loads(conn.execute(
        "SELECT value FROM meta WHERE key='pace_anchor'").fetchone()[0])
    runs = conn.execute("SELECT COUNT(*) FROM activities WHERE source='garmin' "
                        "AND sport_id='run'").fetchone()[0]
    return prof, new_share, old_share, hours, anchor, runs


def render_combined(conn) -> Path:
    prof, new_share, old_share, hours, anchor, runs = _collect(conn)
    fig = plt.figure(figsize=(16.8, 11.0), dpi=200)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.46, wspace=0.30,
                           left=0.055, right=0.985, top=0.855, bottom=0.115)
    panel_zones(fig.add_subplot(gs[0, 0]), prof)
    panel_distribution(fig.add_subplot(gs[0, 1]), old_share, new_share, hours)
    panel_vdot(fig.add_subplot(gs[0, 2]), anchor)
    panel_load(fig.add_subplot(gs[1, 0]), conn, prof)
    panel_scorecard(fig.add_subplot(gs[1, 1:]))

    fig.suptitle("LeaderCoach vs Sigma：2026-11-28 引擎更新后的对账", fontsize=17, y=0.972,
                 fontweight="bold")
    fig.text(0.5, 0.935,
             f"数据：本库 {runs} 场跑步（Garmin，按公里分段）· Sigma 侧取自 11-22/25/26/27 真机对账",
             ha="center", fontsize=9.2, color="#555")
    fig.text(0.5, 0.022,
             "读法（也是边界）：Sigma 的优势是开箱即用与生态；它能给结论但不给数值、不披露公式。"
             "LeaderCoach 的每一个数都能重算——包括我们自己的短板（LTHR 仍是 T1 估计、ML 的 R²<0、"
             "配速锚点存在证据冲突）。",
             ha="center", fontsize=8.3, color="#666")
    OUT_COMBINED.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_COMBINED, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return OUT_COMBINED


def render_split(conn) -> list[Path]:
    """拆成 5 张单图：README 用，按「服务专业运动员」定位裁剪内容。"""
    prof, new_share, old_share, hours, anchor, runs = _collect(conn)
    OUT_SPLIT.mkdir(parents=True, exist_ok=True)
    src = (f"LeaderCoach · 本库 {runs} 场跑步（Garmin，按公里分段）"
           "；Sigma 侧为 2026-11-22/25/26/27 真机对账")
    out = []

    def _fig(w, h, bottom=0.16, height=0.70):
        f = plt.figure(figsize=(w, h), dpi=220)
        return f, f.add_axes([0.06, bottom, 0.90, height])

    # ① 分区锚点
    f, ax = _fig(9.2, 5.0)
    panel_zones(ax, prof, TITLES_PRO["zones"])
    f.text(0.06, 0.045, "读法：分区边界只有锚在乳酸阈（LT2）上才对应代谢状态；"
                        "%HRmax 的边界会随个体阈值位置整体偏移 35 bpm 量级。", fontsize=8, color="#666")
    f.text(0.06, 0.012, src, fontsize=7.2, color="#999")
    p = OUT_SPLIT / "01_hr_zone_anchoring.png"
    f.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(f)
    out.append(p)

    # ② 强度结构
    f, ax = _fig(9.2, 5.0)
    panel_distribution(ax, old_share, new_share, hours, TITLES_PRO["dist"])
    f.text(0.06, 0.045, f"同一批 {hours:.0f} 小时跑步，只换锚点：阈值以上的时间从 56% 降到 14.4%，"
                        "才与「以半马为目标」的训练结构相符。", fontsize=8, color="#666")
    f.text(0.06, 0.012, src, fontsize=7.2, color="#999")
    p = OUT_SPLIT / "02_intensity_structure.png"
    f.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(f)
    out.append(p)

    # ③ 配速锚点
    f, ax = _fig(9.2, 4.4, bottom=0.24, height=0.62)
    panel_vdot(ax, anchor, TITLES_PRO["vdot"], note=False, xlabel=False)
    f.text(0.06, 0.095, "专业决策需要的不是一个更好看的单点，而是「点估计 + 区间 + 冲突标记」："
                        "证据冲突 >3 个 VDOT 点时不跳单场成绩。", fontsize=8, color="#666")
    f.text(0.06, 0.035, "VDOT：本库稳态反解 n=200 + 近期最好成绩下界", fontsize=7.2, color="#999")
    p = OUT_SPLIT / "03_pace_anchor_interval.png"
    f.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(f)
    out.append(p)

    # ④ 负荷
    f, ax = _fig(9.2, 5.2)
    panel_load(ax, conn, prof, TITLES_PRO["load"])
    f.text(0.06, 0.045, "同一堂课：厂商负荷 386 vs 373（无法区分），Banister TRIMP 183 vs 246（可区分）；"
                        "定性结论必须能被数值重算出来。", fontsize=8, color="#666")
    f.text(0.06, 0.012, src, fontsize=7.2, color="#999")
    p = OUT_SPLIT / "04_load_quantified.png"
    f.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(f)
    out.append(p)

    # ⑤ 可审计性
    f = plt.figure(figsize=(9.6, 4.6), dpi=220)
    ax = f.add_axes([0.02, 0.03, 0.96, 0.76])
    f.text(0.02, 0.945, TITLES_PRO["audit"], fontsize=14, fontweight="bold")
    f.text(0.02, 0.902, "面向教练组的可审计性对照（不含消费级易用性）；灰色底列为对方口径",
           fontsize=8.4, color="#666")
    panel_scorecard(ax, SCORECARD_PRO)
    p = OUT_SPLIT / "05_auditability.png"
    f.savefig(p, facecolor="white", bbox_inches="tight")
    plt.close(f)
    out.append(p)
    return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="LeaderCoach vs Sigma 对比图")
    ap.add_argument("--split", action="store_true", help="输出 5 张单图到 assets/vs_sigma/")
    ap.add_argument("--combined", action="store_true", help="输出五合一总览到 results/")
    args = ap.parse_args(argv)
    conn = _conn()
    try:
        outs = []
        if args.split or not args.combined:
            outs += render_split(conn)
        if args.combined or not args.split:
            outs.append(render_combined(conn))
        prof, new_share, old_share, hours, anchor, runs = _collect(conn)
        for p in outs:
            print(f"写入：{p.relative_to(ROOT)}")
        print(f"  分区（新）：{['%.1f' % v for v in new_share]}")
        print(f"  分区（旧）：{['%.1f' % v for v in old_share]}")
        print(f"  VDOT 锚点：{anchor['vdot_point']} {anchor['vdot_range']}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
