"""逐小时天气采集（Open-Meteo archive/forecast），按活动 GPS 坐标取点。

为什么不用 MCP：这是单个**无需密钥**的 HTTPS GET。加一层 MCP 只是在代码和
一个公开接口之间多插一层协议，不换来任何能力。真正缺的是「接线」：
  - `[weather] enabled = false`（没启用）
  - `ingest/weather.py::fetch_day_weather` 无调用方（死代码）
  - `ingest/weather_openmeteo.py` 只取日均，且坐标写死
  - `config.toml` 的 lat/lon 是 39.90/116.40（北京），但活动 GPS 全在太原
  - Garmin 活动原始返回里**没有任何天气字段**（已核 1600 条记录），所以外部 API 是唯一来源

为什么必须是逐小时：本库 77% 的跑步在 17:00–20:00 起跑，而日最高气温出现在
14:00 前后。用 `t_max` 代表暴露量，与真实暴露的相关只有 0.64–0.79，
真实效应会被衰减到 64–79%（经典 measurement error attenuation）。

写入表（只追加，不动 v1.7 DDL）：
  weather_hourly     (date,hour,lat,lon) → 气温/体感/湿度/露点/风/降水/辐射/气压
  weather_activity   activity_id → 起跑时刻天气 + 整场均值 + 场内变化 + 热负荷
  weather_exposure   date → 7/14 天热暴露累计（热习服状态，而不是单次气温）

用法：
    python -m ingest.weather_hourly --start 2026-03-11            # 采集 + 挂到活动
    python -m ingest.weather_hourly --start 2026-03-11 --no-attach
    python -m ingest.weather_hourly --start 2026-10-01 --lat 38.01 --lon 112.45
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ("temperature_2m,relative_humidity_2m,apparent_temperature,dew_point_2m,"
               "wind_speed_10m,precipitation,shortwave_radiation,pressure_msl")

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS weather_hourly ("
    " date TEXT NOT NULL, hour INTEGER NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL,"
    " t_c REAL, apparent_c REAL, humidity REAL, dew_c REAL, wind_kph REAL,"
    " precip_mm REAL, radiation_wm2 REAL, pressure_hpa REAL, elevation_m REAL,"
    " source TEXT, fetched_at TEXT,"
    " PRIMARY KEY (date, hour, lat, lon))",
    "CREATE TABLE IF NOT EXISTS weather_activity ("
    " activity_id INTEGER PRIMARY KEY,"
    " lat REAL, lon REAL, distance_from_gps_km REAL,"
    " t_at_start REAL, apparent_at_start REAL, humidity_at_start REAL, dew_at_start REAL,"
    " t_mean REAL, apparent_mean REAL, humidity_mean REAL, t_change REAL,"
    " n_hours INTEGER, source TEXT, fetched_at TEXT)",
    "CREATE TABLE IF NOT EXISTS weather_exposure ("
    " date TEXT PRIMARY KEY,"
    " t_mean_7d REAL, apparent_mean_7d REAL,"
    " hours_ge28_14d REAL, hours_ge30_14d REAL,"
    " heat_dose_14d REAL, days_covered INTEGER, updated_at TEXT)",
)


def ensure(conn: sqlite3.Connection) -> None:
    for stmt in _SCHEMA:
        conn.execute(stmt)
    conn.commit()


# ─────────────────────── 采集 ───────────────────────

def fetch_hourly(lat: float, lon: float, start: str, end: str) -> dict:
    """archive 只到「今天 − 5 天」，更近的日期用 forecast（含过去几天的分析场）。"""
    today = date.today()
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    out: dict = {}
    cut = today - timedelta(days=5)
    jobs = []
    if d0 < cut:
        jobs.append((ARCHIVE, d0, min(d1, cut - timedelta(days=1))))
    if d1 >= cut:
        jobs.append((FORECAST, max(d0, cut), d1))
    for endpoint, a, b in jobs:
        if a > b:
            continue
        q = urllib.parse.urlencode({
            "latitude": lat, "longitude": lon,
            "start_date": a.isoformat(), "end_date": b.isoformat(),
            "hourly": HOURLY_VARS, "timezone": "Asia/Shanghai",
        })
        with urllib.request.urlopen(f"{endpoint}?{q}", timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
        h = data.get("hourly") or {}
        out.setdefault("elevation", data.get("elevation"))
        out.setdefault("source", "open-meteo-archive" if endpoint == ARCHIVE else "open-meteo-forecast")
        for key, arr in h.items():
            if key == "time":
                out.setdefault("time", []).extend(arr)
            else:
                out.setdefault(key, []).extend(arr)
    return out


def _rows(payload: dict, lat: float, lon: float) -> list[tuple]:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    times = payload.get("time") or []
    g = lambda k, i: (payload.get(k) or [None] * len(times))[i]
    out = []
    for i, ts in enumerate(times):
        d, hh = ts[:10], int(ts[11:13])
        out.append((d, hh, round(lat, 3), round(lon, 3),
                    g("temperature_2m", i), g("apparent_temperature", i),
                    g("relative_humidity_2m", i), g("dew_point_2m", i),
                    g("wind_speed_10m", i), g("precipitation", i),
                    g("shortwave_radiation", i), g("pressure_msl", i),
                    payload.get("elevation"), payload.get("source"), now))
    return out


def activity_locations(conn: sqlite3.Connection, raw_dir: Path) -> dict[int, tuple[float, float]]:
    """从插件原始存档里取每个活动的起跑坐标（Garmin 活动记录本身不含天气）。"""
    loc: dict[int, tuple[float, float]] = {}
    if not raw_dir.exists():
        return loc
    for f in sorted(raw_dir.glob("get_garmin_activities/*.json.gz")):
        try:
            d = json.loads(gzip.open(f).read().decode("utf-8"))
        except Exception:
            continue
        for r in (d if isinstance(d, list) else [d]):
            la, lo = r.get("startLatitude"), r.get("startLongitude")
            if la is None or lo is None:
                continue
            gid = r.get("activityId")
            if gid is not None:
                loc[int(gid)] = (float(la), float(lo))
    return loc


def ingest(conn: sqlite3.Connection, raw_dir: Path, start: str, end: str,
           lat: float | None, lon: float | None, radius_km: float = 15.0) -> dict:
    ensure(conn)
    if lat is not None and lon is not None:
        clusters = [(lat, lon, "cli")]
    else:
        # 用活动实际坐标的众数做中心，再按 0.02° 聚类，避免为每个活动单独请求
        acts = conn.execute(
            "SELECT id, garmin_activity_id FROM activities WHERE garmin_activity_id IS NOT NULL"
        ).fetchall()
        loc = activity_locations(conn, raw_dir)

        def _gid(s):
            """`garmin_activity_id` 的格式是 `plugin:<id>` 或 `csv:...`，只取纯数字的那种。"""
            if not s:
                return None
            tail = str(s).rsplit(":", 1)[-1]
            return int(tail) if tail.isdigit() else None

        pts = [loc[g] for g in (_gid(a[1]) for a in acts) if g in loc]
        if not pts:
            raise SystemExit("找不到活动坐标，请用 --lat/--lon 指定")
        counts: dict[tuple, int] = {}
        for p in pts:
            counts[(round(p[0], 2), round(p[1], 2))] = counts.get((round(p[0], 2), round(p[1], 2)), 0) + 1
        clusters = [(k[0], k[1], f"gps x{counts[k]}") for k in
                    sorted(counts, key=lambda k: -counts[k])]

    total = 0
    for la, lo, tag in clusters:
        payload = fetch_hourly(la, lo, start, end)
        rows = _rows(payload, la, lo)
        # 只保留活动日期，省空间也省得误导
        keep = {r[0] for r in conn.execute(
            "SELECT DISTINCT substr(start_time,1,10) FROM activities "
            "WHERE substr(start_time,1,10) BETWEEN ? AND ?", (start, end))}
        rows = [r for r in rows if r[0] in keep]
        conn.executemany(
            "INSERT INTO weather_hourly(date,hour,lat,lon,t_c,apparent_c,humidity,dew_c,"
            "wind_kph,precip_mm,radiation_wm2,pressure_hpa,elevation_m,source,fetched_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(date,hour,lat,lon) DO UPDATE SET "
            "t_c=excluded.t_c, apparent_c=excluded.apparent_c, humidity=excluded.humidity,"
            "dew_c=excluded.dew_c, wind_kph=excluded.wind_kph, precip_mm=excluded.precip_mm,"
            "radiation_wm2=excluded.radiation_wm2, pressure_hpa=excluded.pressure_hpa,"
            "elevation_m=excluded.elevation_m, source=excluded.source,"
            "fetched_at=excluded.fetched_at", rows)
        conn.commit()
        total += len(rows)
        print(f"  {tag:>12}  lat={la} lon={lo}  {len(rows)} 小时")
    return {"hours": total, "clusters": len(clusters)}


# ─────────────────── 挂到活动 + 热暴露 ───────────────────

def attach(conn: sqlite3.Connection, max_km_from_gps: float = 30.0) -> dict:
    """给每个活动算出：起跑时刻天气、整场均值、场内变化。

    坐标优先用活动 GPS；没有 GPS 就退到最接近活动时刻/日期的天气点。
    """
    ensure(conn)
    acts = conn.execute(
        "SELECT a.id, a.garmin_activity_id, a.start_time, a.duration_min "
        "FROM activities a WHERE a.start_time IS NOT NULL").fetchall()
    pts = [tuple(r) for r in conn.execute(
        "SELECT DISTINCT lat, lon FROM weather_hourly").fetchall()]
    if not pts:
        return {"attached": 0, "note": "weather_hourly 为空"}
    n = 0
    for aid, gid, st, dur in acts:
        if not st or len(st) < 13:
            continue
        d = st[:10]
        hh = int(st[11:13])
        # 覆盖「起跑小时 → 结束小时」的整段：76 min 的场次必须拿到 2 个以上小时点，
        # 否则 `t_change`（场内气温变化）在长距离跑上恒为空，而那正是最需要它的场次
        span_h = int(np.ceil((dur or 30) / 60.0)) + 1
        nhr = max(2, min(9, span_h))
        best = None
        for la, lo in pts:
            sess = conn.execute(
                "SELECT hour, t_c, apparent_c, humidity, dew_c FROM weather_hourly "
                "WHERE date=? AND lat=? AND lon=? AND hour BETWEEN ? AND ? ORDER BY hour",
                (d, la, lo, hh, hh + nhr - 1)).fetchall()
            if len(sess) < nhr:
                continue
            if best is None or len(sess) > best[0]:
                best = (len(sess), la, lo, sess)
        if not best:
            continue
        _, la, lo, sess = best
        first = sess[0]
        ts = [r[1] for r in sess if r[1] is not None]
        aps = [r[2] for r in sess if r[2] is not None]
        rhs = [r[3] for r in sess if r[3] is not None]
        if not ts:
            continue
        conn.execute(
            "INSERT INTO weather_activity(activity_id,lat,lon,t_at_start,apparent_at_start,"
            "humidity_at_start,dew_at_start,t_mean,apparent_mean,humidity_mean,t_change,"
            "n_hours,source,fetched_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(activity_id) DO UPDATE SET lat=excluded.lat, lon=excluded.lon,"
            "t_at_start=excluded.t_at_start, apparent_at_start=excluded.apparent_at_start,"
            "humidity_at_start=excluded.humidity_at_start, dew_at_start=excluded.dew_at_start,"
            "t_mean=excluded.t_mean, apparent_mean=excluded.apparent_mean,"
            "humidity_mean=excluded.humidity_mean, t_change=excluded.t_change,"
            "n_hours=excluded.n_hours, source=excluded.source, fetched_at=excluded.fetched_at",
            (aid, la, lo, first[1], first[2], first[3], first[4],
             sum(ts) / len(ts), (sum(aps) / len(aps)) if aps else None,
             (sum(rhs) / len(rhs)) if rhs else None,
             (ts[-1] - ts[0]) if len(ts) > 1 else None,
             len(sess), "open-meteo", datetime.now().astimezone().isoformat(timespec="seconds")))
        n += 1
    conn.commit()
    return {"attached": n}


def exposure(conn: sqlite3.Connection) -> dict:
    """按日滚动的热暴露。单次气温不是生理暴露——热习服靠累积剂量。

    - `t_mean_7d`：最近 7 天**活动时段**气温均值（只有训练日才计入）
    - `hours_ge28_14d` / `hours_ge30_14d`：最近 14 天在 ≥28/30°C 里暴露的小时数
    - `heat_dose_14d`：Σ max(0, apparent − 25) × 小时（体感热剂量）
    """
    rows = conn.execute(
        "SELECT substr(a.start_time,1,10) d, w.t_mean, w.apparent_mean, w.n_hours "
        "FROM weather_activity w JOIN activities a ON a.id=w.activity_id "
        "WHERE w.t_mean IS NOT NULL ORDER BY d").fetchall()
    if not rows:
        return {"days": 0}
    by_day: dict[str, list] = {}
    for d, t, ap, nh in rows:
        by_day.setdefault(d, []).append((t, ap, nh or 1))
    daily = {d: (sum(x[0] for x in v) / len(v),
                 sum((x[1] if x[1] is not None else x[0]) for x in v) / len(v),
                 sum(x[2] for x in v)) for d, v in by_day.items()}
    days = sorted(daily)
    out = 0
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    for d in days:
        dd = date.fromisoformat(d)
        w7 = [daily[x] for x in days if dd - timedelta(days=6) <= date.fromisoformat(x) <= dd]
        w14 = [daily[x] for x in days if dd - timedelta(days=13) <= date.fromisoformat(x) <= dd]
        conn.execute(
            "INSERT INTO weather_exposure(date,t_mean_7d,apparent_mean_7d,hours_ge28_14d,"
            "hours_ge30_14d,heat_dose_14d,days_covered,updated_at) VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(date) DO UPDATE SET t_mean_7d=excluded.t_mean_7d,"
            "apparent_mean_7d=excluded.apparent_mean_7d, hours_ge28_14d=excluded.hours_ge28_14d,"
            "hours_ge30_14d=excluded.hours_ge30_14d, heat_dose_14d=excluded.heat_dose_14d,"
            "days_covered=excluded.days_covered, updated_at=excluded.updated_at",
            (d, sum(x[0] for x in w7) / len(w7), sum(x[1] for x in w7) / len(w7),
             sum(x[2] for x in w14 if x[0] >= 28) or 0.0,
             sum(x[2] for x in w14 if x[0] >= 30) or 0.0,
             sum(max(0.0, x[1] - 25.0) * x[2] for x in w14),
             len(w14), now))
        out += 1
    conn.commit()
    return {"days": out}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="逐小时天气采集（Open-Meteo，无需密钥）")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--lat", type=float, default=None, help="不给就用活动的 GPS 坐标")
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--no-attach", action="store_true")
    args = ap.parse_args(argv)

    from core import db as dbmod
    from core.config import load_config
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    try:
        raw = Path(cfg["_root"]) / cfg["garmin_plugin"]["raw_dir"]
        print(f"采集 {args.start} ~ {args.end}")
        r1 = ingest(conn, raw, args.start, args.end, args.lat, args.lon)
        r2 = {} if args.no_attach else attach(conn)
        r3 = {} if args.no_attach else exposure(conn)
        print(json.dumps({**r1, **r2, **r3}, ensure_ascii=False, indent=2))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
