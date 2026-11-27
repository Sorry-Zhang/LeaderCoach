"""按冻结协议跑一次完整评估：基线阶梯 + 主指标 + bootstrap + 反作弊检查。

用法：
    python -m ml.eval_run                      # 默认 2024-03-01 ~ 今天
    python -m ml.eval_run --no-checks          # 跳过 sanity checks（快）
    python -m ml.eval_run --out results/x.json

协议见 docs/eval_protocol.md；切分/指标只允许来自 ml/protocol.py。
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from core import db as dbmod
from core.config import load_config
from ml import FEATURE_VERSION
from ml.baseline import build_models, features_2d
from ml.dataset import labels_from_subjective, make_windows_t1
from ml.features import FEATURES, build_panel
from ml.protocol import (
    HORIZON, MIN_DETECTABLE_DELTA, N_FOLDS, PRIMARY_METRIC, PROTOCOL_VERSION,
    SEEDS, WINDOW, assert_window_isolation, binary_metrics, block_bootstrap_diff,
    block_bootstrap_metric_ci, decide, expanding_date_folds, fold_bounds,
)

ART = Path(__file__).resolve().parent / "artifacts"


# ------------------------------------------------------------------ 数据
def load_data(start: str, end: str, ot_policy: str = "exclude"):
    conn = dbmod.get_conn(load_config())
    try:
        df = build_panel(conn, start, end)
    finally:
        conn.close()
    df["label"] = labels_from_subjective(df)
    X, y, dates, pos = make_windows_t1(df, FEATURES, WINDOW, HORIZON)
    # 主指标是二分类「次日疲劳」，第三类（ot）由规则标记、不进主指标。
    # 旧规则用了 hrv_dev_m7/rhr_dev_m7（同为模型输入），修正后该类才从 0 天变成
    # 可数个；但它本质仍是「长跑疲劳」的子集，不单独建模。
    if ot_policy == "exclude":
        keep = y != 2
        n_dropped = int((~keep).sum())
    elif ot_policy == "as_fatigue":
        keep = np.ones(len(y), dtype=bool)
        n_dropped = 0
        y = np.where(y == 2, 1, y)
    else:
        raise ValueError(f"未知 ot_policy: {ot_policy}")
    X, y, dates, pos = X[keep], y[keep], [d for d, k in zip(dates, keep) if k], pos[keep]
    return df, X, y, dates, pos, n_dropped


# ------------------------------------------------------------------ 打分器
def _proba_pos(model, Xf) -> np.ndarray:
    raw = model.predict_proba(Xf)
    if raw.shape[1] == 1:
        cls = int(model.classes_[0])
        return np.full(len(Xf), float(cls))
    j = list(model.classes_).index(1)
    return raw[:, j]


def fit_score(model_factory, X, y, tr, te, mode="last") -> np.ndarray:
    Xf = features_2d(X, mode)
    model = model_factory()
    model.fit(Xf[tr], y[tr])
    return _proba_pos(model, Xf[te])


# ------------------------------------------------------------------ 基线阶梯
def baseline_scores(df, y, pos, tr, te) -> dict:
    """B0-B2：不需要训练的确定性基线，判定阈值都只用训练段的信息。"""
    ytr = y[tr]
    prev_train = float(ytr.mean())
    # B0 多数类 / 常数 = 训练段正类占比
    b0 = np.full(len(te), prev_train)
    # B1 persistence：用 t 日（已知）标签预测 t+1（第三类归入疲劳侧）
    y_prev = pd.to_numeric(
        df["label"].iloc[pos].reset_index(drop=True), errors="coerce")
    b1 = y_prev.to_numpy(dtype=float)[te]
    b1 = np.where(b1 == 2, 1.0, b1)
    b1 = np.where(np.isfinite(b1), b1, prev_train)
    # B2 pillar readiness（t 日已知）：越低越可能 fatigue
    rd = df["pillar_readiness"].iloc[pos].to_numpy(dtype=float)[te]
    med = np.nanmedian(df["pillar_readiness"].iloc[pos].to_numpy(dtype=float)[tr])
    rd = np.where(np.isfinite(rd), rd, med if np.isfinite(med) else 60.0)
    b2 = np.clip((60.0 - rd) / 60.0, -1.0, 1.0)
    return {"B0_prevalence": b0, "B1_persistence": b1, "B2_pillar": b2}


# ------------------------------------------------------------------ 主流程
def run(start: str, end: str, checks: bool = True,
        ot_policy: str = "exclude") -> dict:
    df, X, y, dates, pos, n_ot = load_data(start, end, ot_policy)
    n = len(y)
    y = y.astype(int)
    labels = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    out = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "date_range": {"start": start, "end": end},
        "window": WINDOW, "horizon": HORIZON, "feature_version": FEATURE_VERSION,
        "n_samples": int(n), "class_counts": labels,
        "ot_policy": ot_policy,
        "overtraining_risk_days_affected": n_ot,
        "feature_coverage": {
            c: int(pd.Series(df[c]).notna().sum()) for c in FEATURES
        },
        "primary_metric": PRIMARY_METRIC,
        "min_detectable_delta": MIN_DETECTABLE_DELTA,
        "n_seeds": len(SEEDS),
    }
    if len(np.unique(y)) < 2:
        out["error"] = "只有一个类别，无法评估"
        return out
    if n < 80:
        out["error"] = f"样本仅 {n}，协议要求 >= 80（{MIN_DETECTABLE_DELTA} 检测力不足）"

    folds = expanding_date_folds(dates)
    out["folds"] = fold_bounds(dates, folds)

    # ---- 反作弊 1：窗口隔离（必须通过，否则直接抛错）
    out["check_window_isolation"] = assert_window_isolation(dates, folds, WINDOW)

    # ---- B0-B2 与主模型
    factories = {
        "B3_logreg": lambda: build_models()["logreg"],
        "B4_gbm": lambda: build_models()["gbm"],
    }
    pooled = {k: np.zeros(0) for k in ("B0_prevalence", "B1_persistence",
                                       "B2_pillar", "B3_logreg", "B4_gbm")}
    pooled_y = np.zeros(0, dtype=int)
    pooled_dates = []
    per_fold = {k: [] for k in pooled}

    # seed 只影响 GBM；对确定性模型重复得到相同结果，用于统一 seed 循环
    seed_pooled = {"B3_logreg": [], "B4_gbm": []}
    for si, seed in enumerate(SEEDS):
        preds = {k: [] for k in pooled}
        ys, ds = [], []
        for k, (tr, te) in enumerate(folds, 1):
            base = baseline_scores(df, y, pos, tr, te)
            for name, s in base.items():
                preds[name].append(s)
            for name, fac in factories.items():
                m = fac()
                if name == "B4_gbm":
                    m.set_params(clf__random_state=seed)
                preds[name].append(fit_score(lambda: m, X, y, tr, te))
            ys.append(y[te])
            ds.extend([dates[i] for i in te])
        for name in preds:
            v = np.concatenate(preds[name])
            seed_pooled.setdefault(name, []).append(v)
        if si == 0:
            yy = np.concatenate(ys)
            pooled_y = yy
            pooled_dates = ds
            for name, v in {k: np.concatenate(preds[k]) for k in preds}.items():
                pooled[name] = v
                # 逐折指标（fold agreement 用）
                i = 0
                for k, (tr, te) in enumerate(folds, 1):
                    sl = slice(i, i + len(te))
                    i += len(te)
                    per_fold[name].append(
                        binary_metrics(yy[sl], v[sl])[PRIMARY_METRIC])

    out["metrics_pooled"] = {k: binary_metrics(pooled_y, v) for k, v in pooled.items()}
    out["per_fold_auprc"] = per_fold

    # seed 稳定性（只对训练型模型有变化）
    out["seed_stability"] = {}
    for name in factories:
        vals = [binary_metrics(pooled_y, v)[PRIMARY_METRIC]
                for v in seed_pooled[name]]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if vals:
            out["seed_stability"][name] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }

    # 主指标 CI（block bootstrap）
    out["ci_pooled"] = {
        k: block_bootstrap_metric_ci(pooled_y, v, pooled_dates) for k, v in pooled.items()
    }

    # 最强基线 → 配对 bootstrap 与决策
    base_names = ["B0_prevalence", "B1_persistence", "B2_pillar"]
    best_base = max(base_names,
                    key=lambda k: out["metrics_pooled"][k][PRIMARY_METRIC] or -1)
    out["strongest_baseline"] = best_base
    out["decision"] = {}
    for name in factories:
        boot = block_bootstrap_diff(pooled_y, pooled[name], pooled[best_base],
                                    pooled_dates)
        agree = 0
        for k in range(len(folds)):
            a = per_fold[name][k]
            b = per_fold[best_base][k]
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) \
                    and a > b:
                agree += 1
        out["decision"][name] = {
            "vs": best_base,
            "bootstrap": boot,
            **decide(out["metrics_pooled"][name], out["metrics_pooled"][best_base],
                     boot, agree, len(folds)),
        }

    # 学习曲线：固定最后一折测试集，逐步扩大训练前缀
    out["learning_curve"] = _learning_curve(X, y, folds, dates)

    if checks:
        out["sanity_checks"] = _sanity_checks(df, X, y, dates, pos, folds, out)
    return out


def _learning_curve(X, y, folds, dates) -> list:
    tr, te = folds[-1]
    ks = [k for k in (20, 30, 40, 60, 80, 100, len(tr)) if k <= len(tr)]
    ks = sorted(set(ks))
    out = []
    for k in ks:
        sub = tr[-k:]  # 最近 k 个训练样本（时间上最接近测试段）
        scores = []
        for seed in SEEDS[:3]:
            m = build_models()["gbm"]
            m.set_params(clf__random_state=seed)
            scores.append(binary_metrics(
                y[te], fit_score(lambda: m, X, y, sub, te))[PRIMARY_METRIC])
        scores = [s for s in scores if s is not None and np.isfinite(s)]
        if scores:
            out.append({"k_train": int(k), "auprc_mean": round(float(np.mean(scores)), 4),
                        "auprc_sd": round(float(np.std(scores, ddof=1))
                                          if len(scores) > 1 else 0.0, 4)})
    return out


# ------------------------------------------------------------------ 反作弊
def _sanity_checks(df, X, y, dates, pos, folds, out) -> dict:
    res = {}
    rng = np.random.default_rng(0)

    # (2) 标签置换：打破特征↔标签的对应，AUPRC 应回落到正类占比附近
    y_perm = y.copy()
    rng.shuffle(y_perm)
    preds = []
    for tr, te in folds:
        m = build_models()["gbm"]
        preds.append(fit_score(lambda: m, X, y_perm, tr, te))
    perm_ap = binary_metrics(np.concatenate([y_perm[te] for _, te in folds]),
                             np.concatenate(preds))[PRIMARY_METRIC]
    prev = float(y.mean())
    res["label_permutation"] = {
        "auprc": perm_ap, "prevalence": round(prev, 4),
        "pass": bool(perm_ap is not None and abs(perm_ap - prev) < 0.15),
        "note": "应接近正类占比；显著更高说明有泄漏",
    }

    # (3) 单特征英雄：任一单特征若逼近全模型，说明信号来自单点而非时序结构
    full = out["metrics_pooled"]["B4_gbm"][PRIMARY_METRIC] or 0.0
    singles = {}
    for j, c in enumerate(FEATURES):
        ps, ys = [], []
        for tr, te in folds:
            m = build_models()["gbm"]
            Xf = features_2d(X[:, :, [j]], "last")
            m.fit(Xf[tr], y[tr])
            ps.append(_proba_pos(m, Xf[te]))
            ys.append(y[te])
        ap = binary_metrics(np.concatenate(ys), np.concatenate(ps))[PRIMARY_METRIC]
        if ap is not None and np.isfinite(ap):
            singles[c] = round(ap, 4)
    top = sorted(singles.items(), key=lambda kv: -kv[1])[:3] if singles else []
    res["single_feature_hero"] = {
        "top3": top, "full_model_auprc": full,
        "pass": bool(not top or top[0][1] < full),
        "note": "单特征接近全模型 → 结论应写成「单指标信号」而非「时序建模」",
    }

    # (4) 未来窥视探针：把特征换成 t+1 当天的值（现实中拿不到）
    #     若性能明显上升，说明特征确实含有「事后才知道」的信息。
    try:
        fut = df[FEATURES].to_numpy(dtype=float)
        ok = (pos + 1) < len(df)
        ps, ys = [], []
        for tr, te in folds:
            tr2 = tr[ok[tr]]
            te2 = te[ok[te]]
            m = build_models()["gbm"]
            m.fit(fut[pos[tr2] + 1], y[tr2])
            ps.append(_proba_pos(m, fut[pos[te2] + 1]))
            ys.append(y[te2])
        fut_ap = binary_metrics(np.concatenate(ys), np.concatenate(ps))[PRIMARY_METRIC]
        res["future_peek_probe"] = {
            "auprc": fut_ap, "legit_auprc": full,
            "delta": (round(fut_ap - full, 4)
                      if fut_ap is not None and np.isfinite(fut_ap) else None),
            "note": "delta 明显 >0 说明特征偏「同期/事后」而非「事前」",
        }
    except Exception as exc:  # noqa: BLE001
        res["future_peek_probe"] = {"error": str(exc)}
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-03-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--no-checks", action="store_true")
    p.add_argument("--ot-policy", default="exclude",
                   choices=["exclude", "as_fatigue"],
                   help="第三类(规则标记)在主指标中的处理方式")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    rep = run(a.start, a.end, checks=not a.no_checks, ot_policy=a.ot_policy)
    out = Path(a.out) if a.out else (
        Path(__file__).resolve().parent.parent / "results"
        / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
