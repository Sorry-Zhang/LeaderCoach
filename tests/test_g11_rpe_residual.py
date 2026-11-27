"""G11（主观强度残差）的机制测试。

三条硬约束，任何一条破了都会在真实使用中出错：
  1. **不看未来**：某天的残差只能用严格早于该天的场次
  2. **样本不足不说话**：少于 n_min 时返回 available=False，不硬拟合
  3. **observe 不改计划**：severity=observe/info 的项必须在 apply_gates 里被忽略
"""
from __future__ import annotations

import copy
import sqlite3

import pytest

from core import rpe_residual as R
from core.engine import evaluate_training_forecast
from ml.today import apply_gates

from core.config import load_config

# 用真实配置做基础，只覆盖 G11 相关键（engine 还需要 fitness/acwr 等段落）
CFG = copy.deepcopy(load_config())
CFG["training_forecast"].update(R.DEFAULTS)
# 单元测试里把阈值收紧到 ±1.5，测的是**机制**而不是调好的常数；
# 默认阈值 2.2 的来历由 test_default_threshold_is_calibrated 单独守住。
CFG["training_forecast"].update({"rpe_residual_high": 1.5, "rpe_residual_low": -1.5})


def test_default_threshold_is_calibrated():
    """默认阈值必须是剔除端点后的实测 p85（1.4）。

    来历：RPE=10 的 18 场里 17 场 %HRR<0.85（全力应 ≥0.90），
    说明两端是"类别"不是区间端点。剔除后残差 SD 2.44 → 1.51，
    滚动 3 场 |mean| 的 p85 = 1.52 → 取 1.5。
    早期版本取 1.5（不剔端点）会命中 39.6%，等于天天报警。
    见 scripts/calibrate_g11.py 与 docs/g11_rpe_residual.md §5。
    """
    assert R.DEFAULTS["rpe_residual_high"] == 1.5
    assert R.DEFAULTS["rpe_residual_low"] == -1.5
    assert R.DEFAULTS["rpe_residual_exclude_ends"] is True


def _db(n_normal: int = 45, n_hot: int = 3, hr: int = 150, km: float = 10.0,
        dur: float = 45.0, rpe_normal: int = 3, rpe_hot: int = 8):
    """造一个最小库：n_normal 场正常 + n_hot 场异常，日期从 2026-01-01 起连续。"""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE athlete_profile (hr_rest INTEGER, hr_max INTEGER);
        INSERT INTO athlete_profile VALUES (50, 194);
        CREATE TABLE activities (id INTEGER PRIMARY KEY, start_time TEXT, sport_id TEXT,
                                 distance_km REAL, duration_min REAL, avg_hr INTEGER,
                                 alt_mean_m REAL);
        CREATE TABLE activity_labels (start_time TEXT, rpe INTEGER, feel INTEGER);
    """)
    from datetime import date, timedelta
    d0 = date(2026, 1, 1)
    total = n_normal + n_hot
    for i in range(total):
        d = (d0 + timedelta(days=i)).isoformat()
        conn.execute("INSERT INTO activities VALUES (?,?,?,?,?,?,?)",
                     (i + 1, f"{d} 10:00:00", "run", km, dur, hr, 835.0))
        rpe = rpe_normal if i < n_normal else rpe_hot
        conn.execute("INSERT INTO activity_labels VALUES (?,?,?)", (f"{d} 10:00:00", rpe, 2))
    conn.commit()
    return conn, (d0 + timedelta(days=total - 1)).isoformat(), d0


# ─────────────── 1. 不看未来 ───────────────

def test_fit_uses_only_past_sessions():
    conn, last, d0 = _db()
    m = R.fit(conn, CFG, before_day=last)          # 只用 < last
    assert m is not None
    assert m["n"] == 47                            # 最后一场被排除
    # 把日期提前到第 10 天 → 样本不足
    early = R.fit(conn, CFG, before_day=d0.isoformat())
    assert early is None


def test_recent_ignores_today_session():
    """当天的那场课不能进入残差——训练预测是早上给的。"""
    conn, last, _ = _db()
    r = R.recent(conn, CFG, last)
    assert r["available"]
    assert last not in r["dates"]


def test_insufficient_sample_says_so():
    conn, last, _ = _db(n_normal=20, n_hot=0)
    r = R.recent(conn, CFG, last)
    assert not r["available"]
    assert "40" in r["reason"]


def test_disabled_flag():
    conn, last, _ = _db()
    cfg = {"training_forecast": {**R.DEFAULTS, "rpe_residual_enabled": False}}
    r = R.recent(conn, cfg, last)
    assert not r["available"] and r["reason"] == "disabled"


# ─────────────── 2. 方向正确 ───────────────

def test_detects_hot_streak():
    conn, last, d0 = _db(n_normal=45, n_hot=4, rpe_hot=9)
    r = R.explain(conn, CFG, last)
    assert r["level"] == "high"
    assert r["mean_resid"] >= 1.5


def test_detects_easy_streak():
    # 「异常轻松」必须用**可用档位**（2–9），因为 1 是端点、会被排除。
    # 用 rpe=2 而不是 1：这才是区间尺度上的低值。
    conn, last, d0 = _db(n_normal=45, n_hot=4, rpe_hot=2, rpe_normal=6)
    r = R.explain(conn, CFG, last)
    assert r["level"] == "low"
    assert r["mean_resid"] <= -1.5


def test_normal_data_is_normal():
    conn, last, _ = _db(n_normal=50, n_hot=0)
    r = R.explain(conn, CFG, last)
    assert r["level"] == "normal"


def test_thresholds_exposed_for_detail():
    conn, last, _ = _db()
    r = R.explain(conn, CFG, last)
    assert r["threshold_high"] == pytest.approx(1.5)   # 来自上面的测试专用 CFG
    assert r["threshold_low"] == pytest.approx(-1.5)
    assert r["mode"] == "observe"


# ─────────────── 3. 引擎映射 ───────────────

def test_engine_emits_observe_by_default():
    items = evaluate_training_forecast(
        {"rpe_residual": {"available": True, "level": "high", "mode": "observe",
                          "mean_resid": 2.5, "n_sessions": 3, "text": "偏高"}}, CFG)
    g11 = [i for i in items if i["gate"] == "G11"]
    assert len(g11) == 1
    assert g11[0]["severity"] == "observe"
    assert g11[0]["user_choice_required"] is True


def test_engine_enforce_mode():
    items = evaluate_training_forecast(
        {"rpe_residual": {"available": True, "level": "high", "mode": "enforce",
                          "mean_resid": 2.5, "n_sessions": 3, "text": "偏高"}}, CFG)
    g11 = [i for i in items if i["gate"] == "G11"][0]
    assert g11["severity"] == "enforce"
    assert g11["user_choice_required"] is False


def test_engine_low_is_info_only():
    items = evaluate_training_forecast(
        {"rpe_residual": {"available": True, "level": "low", "mode": "enforce",
                          "mean_resid": -2.5, "n_sessions": 3, "text": "偏低"}}, CFG)
    g11 = [i for i in items if i["gate"] == "G11"][0]
    assert g11["severity"] == "info"       # 偏低永不降级


def test_engine_unavailable_emits_nothing():
    for ctx in ({"available": False}, {"available": True, "level": "normal"}, {}):
        items = evaluate_training_forecast({"rpe_residual": ctx}, CFG)
        assert not [i for i in items if i["gate"] == "G11"]


# ─────────────── 4. observe 不改计划 ───────────────

SESSIONS = [{"sport_id": "run", "slot": "quality", "planned_rpe": 8,
             "planned_min": 50, "planned_au": 300}]


@pytest.mark.parametrize("sev,expect_rpe", [
    ("observe", 8), ("info", 8), ("enforce", 3), (None, 3),
])
def test_apply_gates_respects_severity(sev, expect_rpe):
    item = {"gate": "G11", "action": "x"}
    if sev is not None:
        item["severity"] = sev
    out, _ = apply_gates(SESSIONS, [item])
    assert out[0]["planned_rpe"] == expect_rpe


def test_apply_gates_legacy_items_still_work():
    """老数据没有 severity 字段，必须按 enforce 处理（向后兼容）。"""
    out, acts = apply_gates(SESSIONS, [{"gate": "G2"}])
    assert out == [] and "休息" in acts[0]

# ─────────────── 5. 海拔漂移与标签质量 ───────────────

def test_altitude_shift_is_flagged():
    """外出到低海拔时残差不可跨地点比较，必须被标记出来。"""
    conn, last, d0 = _db(n_normal=45, n_hot=4, rpe_hot=3, rpe_normal=5)
    conn.execute("UPDATE activities SET alt_mean_m=81.0 WHERE id>45")
    r = R.explain(conn, CFG, last)
    assert r.get("quality") == "alt_shift", r
    assert abs(r["alt_shift"]) > 300


def test_altitude_shift_never_enforces():
    """quality != ok 时，即使 mode=enforce 也只能 observe。"""
    items = evaluate_training_forecast(
        {"rpe_residual": {"available": True, "level": "high", "mode": "enforce",
                          "quality": "alt_shift", "mean_resid": 3.0,
                          "n_sessions": 3, "text": "偏高", "alt_shift": -750}}, CFG)
    g11 = [i for i in items if i["gate"] == "G11"][0]
    assert g11["severity"] == "observe"
    assert "海拔" in g11["action"]
    out, acts = apply_gates(SESSIONS, items)
    assert out[0]["planned_rpe"] == 8 and acts == []


def test_endpoint_heavy_window_suppresses_conclusion():
    """最近窗口全是端点答案 → 不给结论，并说明原因。"""
    # 最后 3 场（严格早于 last）全设成 RPE=10 → 窗口内没有可用档位
    conn, last, d0 = _db(n_normal=45, n_hot=4, rpe_hot=10)
    r = R.recent(conn, CFG, last)
    assert not r["available"], r
    assert "端点" in r["reason"]
