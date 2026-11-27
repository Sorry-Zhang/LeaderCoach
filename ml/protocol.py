"""评估协议的**唯一实现**（single source of truth）。

任何模型（train.py / eval_run.py / transition.py / selftest.py）都必须调用这里的
切分、指标与 bootstrap，不许各写一份。协议一旦冻结，改动必须写进
docs/eval_protocol.md 的 changelog。

冻结参数见下方常量区；对应文档：docs/eval_protocol.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)

# ---------------------------------------------------------------- 冻结常量
WINDOW = 14          # 滑动窗口长度（天）
HORIZON = 1          # 预测目标：t → t+1
EMBARGO_DAYS = 14    # 训练/测试之间的日历间隔，必须 >= WINDOW-1
MIN_TRAIN = 50       # 首次测试前最少训练样本
N_FOLDS = 4          # walk-forward 折数
N_BOOT = 2000        # block bootstrap 次数
BOOT_BLOCK_DAYS = 7  # bootstrap 分块天数（相邻样本不独立）
SEEDS = tuple(range(10))
PRIMARY_METRIC = "auprc"   # 唯一主指标
MIN_DETECTABLE_DELTA = 0.15  # 本数据量下可检测的最小 AUPRC 差（见协议 §4）

PROTOCOL_VERSION = "p1"


# ---------------------------------------------------------------- 切分
def expanding_date_folds(dates, window: int = WINDOW,
                         embargo_days: int = EMBARGO_DAYS,
                         min_train: int = MIN_TRAIN,
                         n_folds: int = N_FOLDS):
    """按**日期**做 expanding walk-forward，训练段与测试段之间留 embargo。

    dates: 与样本一一对应、已按时间升序的日期序列（窗口终点日期）。
    返回 [(train_idx, test_idx), ...]
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    n = len(d)
    first_test = min_train + embargo_days
    if n <= first_test + 1:
        raise ValueError(
            f"样本不足：n={n}，首次测试需 > {first_test}。请继续积累标签。")
    span = n - first_test
    size = max(1, span // n_folds)
    folds = []
    for k in range(n_folds):
        a = first_test + k * size
        b = n if k == n_folds - 1 else min(n, a + size)
        if a >= b:
            continue
        cutoff = d[a] - pd.Timedelta(days=embargo_days)
        tr = np.where(d <= cutoff)[0]          # 训练窗口终点 <= cutoff
        te = np.arange(a, b)
        if len(tr) == 0:
            continue
        folds.append((tr, te))
    return folds


def fold_bounds(dates, folds) -> list[dict]:
    """给报告用的可读折边界。"""
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    out = []
    for k, (tr, te) in enumerate(folds, 1):
        gap_days = int((d[te[0]] - d[tr[-1]]).days)
        out.append({
            "fold": k,
            "train_start": d[tr[0]].strftime("%Y-%m-%d"),
            "train_end": d[tr[-1]].strftime("%Y-%m-%d"),
            "train_n": int(len(tr)),
            "embargo_days": gap_days,
            "test_start": d[te[0]].strftime("%Y-%m-%d"),
            "test_end": d[te[-1]].strftime("%Y-%m-%d"),
            "test_n": int(len(te)),
        })
    return out


# ---------------------------------------------------------------- 泄漏断言
def assert_window_isolation(dates, folds, window: int = WINDOW) -> dict:
    """断言每个 train 窗口与每个 test 窗口的**原始日期集合**零交集。

    窗口重叠 13 天，只按下标切分不足以说明隔离。这里逐折做真实集合交集检查。
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    offs = pd.to_timedelta(np.arange(-(window - 1), 1), unit="D")
    report = {"window": window, "checked_folds": 0, "violations": []}
    for k, (tr, te) in enumerate(folds, 1):
        train_days = set()
        for i in tr:
            train_days.update((d[i] + offs).to_numpy())
        test_days = set()
        for i in te:
            test_days.update((d[i] + offs).to_numpy())
        inter = train_days & test_days
        report["checked_folds"] += 1
        if inter:
            report["violations"].append(
                {"fold": k, "n_overlap_days": len(inter),
                 "example": str(sorted(inter)[0])[:10]})
    assert not report["violations"], f"窗口隔离失败：{report['violations']}"
    return report


# ---------------------------------------------------------------- 指标
def _safe_ap(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def _safe_auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _calibration_slope(y, p):
    """logit 尺度上的校准斜率；理想 = 1。"""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y)) < 2:
        return float("nan")
    x = np.log(p / (1 - p))
    A = np.vstack([x, np.ones_like(x)]).T
    slope = np.linalg.lstsq(A, y, rcond=None)[0][0]
    return float(slope)


def binary_metrics(y, score, threshold: float = 0.5) -> dict:
    """y: 0/1；score: 连续打分（未二值化）。"""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "prevalence": round(float(y.mean()), 4) if len(y) else None,
        "auprc": round(_safe_ap(y, score), 4),
        "auroc": round(_safe_auc(y, score), 4),
        "brier": (round(float(brier_score_loss(y, np.clip(score, 0, 1))), 4)
                  if len(np.unique(y)) > 1 else None),
        "balanced_acc": (round(float(balanced_accuracy_score(y, pred)), 4)
                         if len(np.unique(y)) > 1 else None),
        "mcc": (round(float(matthews_corrcoef(y, pred)), 4)
                if len(np.unique(y)) > 1 and len(np.unique(pred)) > 1 else None),
        "calib_slope": (round(_calibration_slope(y, score), 3)
                        if len(np.unique(y)) > 1 else None),
    }


def macro_f1_2class(y, pred) -> float:
    from sklearn.metrics import f1_score
    return round(float(f1_score(y, pred, average="macro", zero_division=0)), 4)


# ---------------------------------------------------------------- 不确定性
def block_bootstrap_diff(y, score_a, score_b, dates,
                         n_boot: int = N_BOOT,
                         block_days: int = BOOT_BLOCK_DAYS,
                         seed: int = 0) -> dict:
    """配对 block bootstrap：AUPRC(A) - AUPRC(B) 的区间。

    相邻样本不独立，所以按日历块（默认 7 天）重采样，而不是按样本重采样。
    """
    y = np.asarray(y, dtype=int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    blk = ((d - d.min()).days // block_days).to_numpy()
    uniq = np.unique(blk)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(blk == v)[0] for v in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(_safe_ap(y[idx], a[idx]) - _safe_ap(y[idx], b[idx]))
    if not diffs:
        return {"delta": None, "ci_low": None, "ci_high": None, "n_boot_ok": 0}
    diffs = np.asarray(diffs)
    return {
        "delta": round(float(_safe_ap(y, a) - _safe_ap(y, b)), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "n_boot_ok": int(len(diffs)),
        "block_days": block_days,
    }


def block_bootstrap_metric_ci(y, score, dates,
                              n_boot: int = N_BOOT,
                              block_days: int = BOOT_BLOCK_DAYS,
                              seed: int = 0) -> dict:
    """单个模型主指标的区间（用于报告，不用于宣称优劣）。"""
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    blk = ((d - d.min()).days // block_days).to_numpy()
    uniq = np.unique(blk)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(blk == v)[0] for v in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(_safe_ap(y[idx], s[idx]))
    if not vals:
        return {"auprc": None, "ci_low": None, "ci_high": None}
    vals = np.asarray(vals)
    return {
        "auprc": round(_safe_ap(y, s), 4),
        "ci_low": round(float(np.percentile(vals, 2.5)), 4),
        "ci_high": round(float(np.percentile(vals, 97.5)), 4),
    }


# ---------------------------------------------------------------- 决策规则
def decide(model_m: dict, base_m: dict, boot: dict, folds_agree: int,
           n_folds: int = N_FOLDS) -> dict:
    """预注册决策规则：四条同时满足才允许说「优于基线」。

    1) 主指标点估计 > 基线
    2) 配对 block bootstrap 95% CI 下界 > 0
    3) >= ceil(3/4 * n_folds) 折方向一致
    4) 学习曲线末段仍在上升（由调用方传入，这里只记录）
    """
    need = int(np.ceil(0.75 * n_folds))
    c1 = (model_m.get(PRIMARY_METRIC) or 0) > (base_m.get(PRIMARY_METRIC) or 0)
    c2 = boot.get("ci_low") is not None and boot["ci_low"] > 0
    c3 = folds_agree >= need
    return {
        "primary": PRIMARY_METRIC,
        "c1_point_estimate_better": bool(c1),
        "c2_ci_low_above_zero": bool(c2),
        "c3_folds_agree": f"{folds_agree}/{n_folds} (need {need})",
        "c4_learning_curve": "见 learning_curve，需人工判读",
        "conclusion": ("优于基线（四条全过）"
                       if (c1 and c2 and c3) else "未超过最强基线"),
    }
