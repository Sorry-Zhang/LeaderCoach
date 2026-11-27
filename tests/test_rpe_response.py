"""ml/rpe_response.py 的机制测试。

重点不是拟合得好不好（那是报告的事），而是三件工程约定：
  1. walk-forward **不泄漏未来**（训练集永远在测试集之前）
  2. 覆盖率计算对离散目标取整后仍然正确
  3. 折点（hinge）规格保证 %HRR 提升不会让预测下降（单调）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import rpe_response as R


def _fake(n: int = 200, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "d": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "start_time": pd.date_range("2026-01-01", periods=n, freq="D").astype(str),
        "hhr": rng.uniform(0.55, 0.95, n),
        "logdur": rng.uniform(3.0, 4.6, n),
        "rel_speed": rng.uniform(0.85, 1.15, n),
        "alt_sd_m": rng.uniform(0, 20, n),
        "t_mean": rng.uniform(5, 32, n),
    })
    d["hinge80"] = (d["hhr"] - 0.80).clip(lower=0)
    # RPE 与 %HRR 有真实关系 + 噪声
    lin = 2.0 + 12.0 * d["hhr"] + 8.0 * d["hinge80"]
    d["rpe"] = np.clip(np.round(lin + rng.normal(0, 1.5, n)), 1, 10)
    d["hard"] = (d["rpe"] >= R.HARD_RPE).astype(int)
    return d


def test_walk_forward_never_sees_future():
    d = _fake(160)
    wf = R.walk_forward(d, ["hhr"], block=10, min_train=60)
    rows = wf["rows"]
    assert len(rows) > 0
    # 训练样本数应随测试日期单调不减 —— 说明是扩展窗口而非随机切分
    assert rows["train_n"].is_monotonic_increasing
    # 第一条测试的训练量恰为 min_train
    assert rows["train_n"].iloc[0] == 60
    # 所有测试日期都在训练集之后
    train_dates = set(d["d"].iloc[:60])
    assert rows["d"].iloc[0] not in train_dates


def test_walk_forward_short_sample():
    d = _fake(40)
    wf = R.walk_forward(d, ["hhr"], min_train=60)
    assert "note" in wf


def test_perfect_model_has_tight_interval():
    """残差为 0 时，预测标准差应接近 0、覆盖率接近 1。"""
    d = _fake(160, seed=1)
    # 无噪声线性关系；必须夹到 1–10，否则真值会超出量表（真实数据不可能）
    d["rpe"] = np.clip(2.0 + 8.0 * d["hhr"], 1, 10)
    wf = R.walk_forward(d, ["hhr"], block=10, min_train=60)
    s = R.score(wf["rows"], "perfect")
    assert s["width90"] < 1.0
    assert s["cov90"] > 0.95
    assert s["mae"] < 0.2


def test_noise_only_model_has_wide_interval():
    """RPE 与特征无关时，区间应接近量程，且模型不比基线好。"""
    rng = np.random.default_rng(9)
    d = _fake(200)
    d["rpe"] = rng.integers(1, 11, len(d))
    wf0 = R.walk_forward(d, [], block=10, min_train=60)
    wf1 = R.walk_forward(d, ["hhr"], block=10, min_train=60)
    s0, s1 = R.score(wf0["rows"], "M0"), R.score(wf1["rows"], "M1")
    assert s0["width90"] > 5.0
    assert abs(s1["width90"] - s0["width90"]) < 1.0


def test_interval_is_clipped_to_scale():
    d = _fake(200)
    wf = R.walk_forward(d, ["hhr"], block=10, min_train=60)
    s = R.score(wf["rows"], "clip")
    assert s["cov90"] <= 1.0
    assert s["width90"] <= 9.0        # 量表 1..10 → 最大宽 9


def test_score_empty():
    s = R.score(pd.DataFrame(columns=["y", "mu", "sd", "d", "train_n"]), "empty")
    assert s["n"] == 0


def test_hinge_gives_monotone_surface():
    """折点规格下，%HRR 从 0.55 走到 0.95 时点估计必须单调不减。"""
    d = _fake(220)
    cols = R.FEATURES["M1_生理"]
    m = R._fit(d, cols)
    mus = []
    for h in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        row = pd.DataFrame([{"hhr": h, "hinge80": max(0.0, h - 0.80),
                             "logdur": np.log(40), "rel_speed": 1.0}])
        mu, _ = R._predict(m, row, cols)
        mus.append(float(mu[0]))
    assert all(b >= a - 1e-9 for a, b in zip(mus, mus[1:])), mus


def test_design_shapes():
    d = _fake(50)
    assert R._design(d, []).shape == (50, 1)
    X = R._design(d, ["hhr", "logdur"])
    assert X.shape == (50, 3)
    assert np.all(X[:, -1] == 1.0)


def test_anchoring_counts_ends():
    d = pd.DataFrame({"rpe": [1, 1, 2, 3, 4, 5, 9, 10, 10, 10]})
    a = R.anchoring(d)
    assert a["n"] == 10 and a["at_1"] == 2 and a["at_10"] == 3
    assert a["ends_share"] == pytest.approx(0.5)
    assert 9 in a["levels_used"]


def test_hard_session_requires_both_classes():
    d = _fake(200)
    d["hard"] = 0                      # 全无硬课
    out = R.hard_session(d, R.FEATURES["M1_生理"])
    assert "note" in out or out["auprc"] == 0.0


def test_hard_session_detects_signal():
    """人造数据里让硬课完全由 %HRR 决定 → AUROC 应很高。"""
    d = _fake(240, seed=5)
    d["hard"] = (d["hhr"] > 0.85).astype(int)
    out = R.hard_session(d, ["hhr"])
    assert out.get("auroc", 0) > 0.9


def test_conditional_table_monotone_in_hhr():
    d = _fake(260)
    t = R.conditional_table(d)
    cells = t["cells"]
    for du in (20, 40, 60, 90):
        seq = [c["mu"] for c in cells if c["dur_min"] == du]
        assert all(b >= a - 1e-9 for a, b in zip(seq, seq[1:])), (du, seq)


def test_residual_signal_shape():
    d = _fake(220)
    r = R.residual_signal(d)
    assert r["n"] > 100
    assert r["sd"] > 0
    assert len(r["by_month"]) >= 2
    assert "mde_per_30d" in r
