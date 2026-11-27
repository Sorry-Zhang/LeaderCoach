"""回填：逐场绝对海拔 → activities（alt_mean_m 等 9 列）。

背景（docs/altitude_weather_effects.md §4.7 第 4 条漏洞）
--------------------------------------------------------
海拔此前是用「日期窗口」代理的：`2026-08-12 ~ 08-30` 视为石家庄（~81 m），
其余视为太原（~835 m）。这个代理在两种情况下会**静默失效**：
  1. 去了一个没记录的新地点 —— 会被错算成「主场」；
  2. 一周内往返两地 —— 只能二选一。

FIT 的 `enhanced_altitude` 一直在库里（`core/grade.py` 用它算 GAP），
只是**绝对值没留下来**。本脚本把它补上。

做法
----
1. `core.altitude.ensure_columns()` 幂等追加列；
2. 按文件名 `<activityId>.fit` 归到 activities（与 backfill_splits 同一套匹配逻辑，
   失败时回落到开始时刻 ±90 分钟）；
3. 室内活动（`indoor=1` 或运动类型属室内）标 `alt_status='indoor'`，不参与海拔分析；
4. 采样点 < 20 标 `partial`。

用法
----
    python -m scripts.backfill_altitude --dry-run     # 只看会改什么
    python -m scripts.backfill_altitude               # 写入
    python -m scripts.backfill_altitude --rebuild     # 同时覆盖已有 ok 的行
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import altitude as altmod        # noqa: E402
from core import db as dbmod               # noqa: E402
from core.config import load_config        # noqa: E402
from ingest import fit_parser              # noqa: E402


def _fit_root(cfg: dict) -> Path:
    p = Path(cfg["garmin_plugin"].get("fit_dir") or "data/garmin_fit")
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def _fit_files(cfg: dict, conn) -> list[Path]:
    """收集所有可能存放 FIT 的目录。

    坑：插件版本迭代后下载目录变过——早期写进项目的 data/garmin_fit，
    后来写进 Cherry Studio 自己的 data/garmin_fit。只扫配置目录会漏掉新活动的 FIT，
    表现是「回填成功但最近几周没有海拔」。所以：
      1) 配置的 fit_dir；
      2) `activities.fit_path` 里出现过的所有目录（DB 自己记得文件在哪）；
      3) `config.toml` 的 garmin_plugin.mcp_js 同级的 data/garmin_fit（插件默认位置）。
    """
    roots = {_fit_root(cfg)}
    try:
        for (p,) in conn.execute("SELECT DISTINCT fit_path FROM activities "
                                 "WHERE fit_path IS NOT NULL"):
            d = Path(str(p)).parent
            if d.exists():
                roots.add(d)
    except Exception:  # noqa: BLE001
        pass
    try:
        mcp_js = Path(str(cfg["garmin_plugin"].get("mcp_js") or ""))
        # .../node_modules/dsh-plugin-garmin-connect/lib/mcp.js → 上溯找 data/garmin_fit
        for up in list(mcp_js.parents)[:8]:
            cand = up / "data" / "garmin_fit"
            if cand.exists():
                roots.add(cand)
    except Exception:  # noqa: BLE001
        pass
    seen: dict[str, Path] = {}
    for r in roots:
        if not r.exists():
            continue
        for f in r.rglob("*.fit"):
            seen.setdefault(f.name, f)      # 同名只取一份
    return sorted(seen.values())


def _indoor_ids(conn) -> set[int]:
    """室内活动：indoor=1，或运动类型属于室内项目。"""
    ids: set[int] = set()
    try:
        for r in conn.execute("SELECT id FROM activities WHERE indoor=1"):
            ids.add(int(r[0]))
    except Exception:  # noqa: BLE001
        pass
    try:
        for r in conn.execute(
                "SELECT id FROM activities WHERE sport_id IN (%s)"
                % ",".join("?" * len(altmod.INDOOR_SPORTS)), altmod.INDOOR_SPORTS):
            ids.add(int(r[0]))
    except Exception:  # noqa: BLE001
        pass
    return ids


def _match_by_stem(conn, stem: str):
    """文件名即 Garmin activityId（插件下载命名 <activityId>.fit）。"""
    if not stem.isdigit():
        return None
    return conn.execute(
        "SELECT id FROM activities WHERE garmin_activity_id IN (?,?,?) "
        "OR fit_path LIKE ? ORDER BY id DESC LIMIT 1",
        (f"plugin:{stem}", stem, f"plugin:{stem}", f"%{stem}%")).fetchone()


def _unmatched_report(conn, cfg: dict, hits: int, total: int, dry: bool = False) -> dict:
    """报告哪些活动没有 FIT，避免「回填成功」掩盖覆盖缺口。"""
    if dry:                      # 列还不存在，只报活动总数
        n = conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
        return {"alt_ok": None, "alt_partial": None, "alt_indoor": None,
                "no_alt_yet": None, "activities": n,
                "fit_files": total, "matched": hits}
    rows = conn.execute(
        "SELECT COUNT(*) FILTER (WHERE alt_status='ok'),"
        "       COUNT(*) FILTER (WHERE alt_status='partial'),"
        "       COUNT(*) FILTER (WHERE alt_status='indoor'),"
        "       COUNT(*) FILTER (WHERE alt_status IS NULL),"
        "       COUNT(*) FROM activities").fetchone()
    return {"alt_ok": rows[0], "alt_partial": rows[1], "alt_indoor": rows[2],
            "no_alt_yet": rows[3], "activities": rows[4],
            "fit_files": total, "matched": hits}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="回填逐场绝对海拔到 activities")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild", action="store_true",
                    help="覆盖已经是 ok 的行（默认跳过，避免无意义重算）")
    args = ap.parse_args(argv)

    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    if not args.dry_run:
        altmod.ensure_columns(conn)
        conn.commit()

    files = _fit_files(cfg, conn)
    indoor = _indoor_ids(conn)
    base = _base_alt(conn)
    print(f"FIT 文件 {len(files)} 个；室内活动 {len(indoor)} 个")

    done = skipped = failed = matched_gps = 0
    per_site: dict[str, int] = {}
    for f in files:
        try:
            info = fit_parser.extract_splits(f)
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        stats = info.get("alt_stats")
        if not stats:
            failed += 1
            continue
        act = _match_by_stem(conn, f.stem)
        if act is None:
            failed += 1
            continue
        aid = int(act[0])
        cur = altmod.read_activity(conn, aid)
        # 跳过条件：状态与采样数都没变。只看 status=='ok' 会让「missing/partial」
        # 的行每轮都重写一次（幂等性检查会看到 written 一直非零）。
        if (not args.rebuild
                and cur.get("alt_status") == (stats.get("status") or "missing")
                and cur.get("alt_samples") == stats.get("samples")):
            skipped += 1
            matched_gps += 1
            lbl = altmod.site_label(cur.get("alt_mean_m"), base)
            per_site[lbl] = per_site.get(lbl, 0) + 1
            continue
        is_indoor = 1 if aid in indoor else None
        if not args.dry_run:
            altmod.write_activity(conn, aid, stats, indoor=is_indoor)
        lbl = "indoor" if is_indoor else altmod.site_label(
            stats.get("mean_m"), base)
        per_site[lbl] = per_site.get(lbl, 0) + 1
        done += 1
        matched_gps += 1

    if not args.dry_run:
        conn.commit()
    report = _unmatched_report(conn, cfg, matched_gps, len(files), dry=args.dry_run)
    report.update({"written": done, "skipped_ok": skipped, "failed": failed,
                   "dry_run": args.dry_run, "site_mix": per_site})
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # 覆盖度提示：有多少活动仍然没有任何海拔
    if report["no_alt_yet"]:
        print(f"\n注意：仍有 {report['no_alt_yet']} 个活动没有海拔"
              "（多半是只有 CSV/插件摘要、没有下载 FIT）")
    conn.close()


def _base_alt(conn) -> float | None:
    """常训海拔：全库已填海拔的中位数（稳健，不受几次外出影响）。

    列还不存在时（首次 dry-run）返回 None，调用方退化成「绝对米数」标签。
    """
    try:
        vals = [r[0] for r in conn.execute(
            "SELECT alt_mean_m FROM activities "
            "WHERE alt_status='ok' AND alt_mean_m IS NOT NULL")]
    except Exception:  # noqa: BLE001
        return None
    return statistics.median(vals) if vals else None


if __name__ == "__main__":
    main()
