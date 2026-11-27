from __future__ import annotations

import argparse
import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np

from core import db as dbmod
from core.config import load_config
from ml import FEATURE_VERSION, db as mldb
from ml.baseline import build_models, features_2d
from ml.dataset import labels_from_subjective, make_windows_t1
from ml.evaluate import pillar_baseline, two_class_metrics
from ml.features import FEATURES, build_panel
from ml.protocol import (
    HORIZON, PROTOCOL_VERSION, WINDOW, assert_window_isolation, binary_metrics,
    expanding_date_folds,fold_bounds)

def run(start: str, end: str, window: int = WINDOW, mode: str = "last",
        horizon: int = HORIZON, save: bool = False) -> dict:
    """协议版训练入口：t 日输入 → t+horizon 标签，expanding date folds + embargo。"""
    cfg = load_config()
    conn = dbmod.get_conn(cfg)
    mldb.ensure_schema(conn)

    df = build_panel(conn, start, end)
    df["label"] = labels_from_subjective(df)
    X, y, dates, _pos = make_windows_t1(df, FEATURES, window, horizon)
    keep = y != 2  # 第三类由规则标记，不进二分类主指标
    X, y = X[keep], y[keep]
    dates = [d for d, k in zip(dates, keep) if k]
    if len(X) < 80:
        conn.close()
        return {"error": f"可用样本仅 {len(X)}，协议要求 >= 80。请先补数据覆盖度。",
                "coverage": _coverage(df)}

    folds = expanding_date_folds(dates)
    report = {"protocol_version": PROTOCOL_VERSION, "window": window,
              "horizon": horizon, "mode": mode, "n_samples": int(len(X)),
              "n_folds": len(folds), "feature_version": FEATURE_VERSION,
              "folds": fold_bounds(dates, folds),
              "check_window_isolation": assert_window_isolation(dates, folds, window),
              "models": {}, "pillar_baseline": pillar_baseline(df)}

    for name, model in build_models().items():
        yt, yp, ps = [], [], []
        for tr, te in folds:
            if len(np.unique(y[tr])) < 2:
                continue
            Xf = features_2d(X, mode)
            model.fit(Xf[tr], y[tr])
            pred = model.predict(Xf[te])
            raw = model.predict_proba(Xf[te])
            j = list(model.classes_).index(1) if 1 in model.classes_ else 0
            ps.append(raw[:, j])
            yt.extend(y[te].tolist())
            yp.extend(pred.tolist())
        if not ps:
            report["models"][name] = {"error": "所有折训练集均只有单一类别"}
            continue
        score = np.concatenate(ps)
        m = binary_metrics(np.asarray(yt), score)
        m["macro_f1"] = round(float(__import__("sklearn.metrics", fromlist=["f1_score"])
                                    .f1_score(yt, yp, average="macro",
                                              zero_division=0)), 4)
        report["models"][name] = m

    if not save:
        report["saved"] = None
        report["warning"] = ("未写 model.pkl（默认不落盘）：当前指标未超过旧 pillar 基线，"
                            "落盘会让 ml.predict 产出误导性状态。确需产物时加 --save。")
        conn.close()
        return report

    best_model = build_models()["gbm"]
    Xf = features_2d(X, mode)
    best_model.fit(Xf, y)
    out_dir = Path(__file__).resolve().parent / "artifacts"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "model.pkl", "wb") as f:
        pickle.dump({"model": best_model, "features": FEATURES, "window": window,
                     "mode": mode, "horizon": horizon,
                     "label_task": "binary_fatigue_t+1",
                     "protocol_version": PROTOCOL_VERSION,
                     "feature_version": FEATURE_VERSION}, f)
    report["saved"] = str(out_dir / "model.pkl")
    report["warning"] = ("仅当 eval_run 的决策规则四条全过时，此产物才可用于推理；"
                         "否则保留为研究原型。")
    conn.close()
    return report

def _coverage(df) -> dict:
    return {
        "days": int(len(df)),
        "hrv_days": int(df["hrv"].notna().sum()),
        "sleep_days": int(df["sleep"].notna().sum()),
        "rhr_days": int(df["rhr"].notna().sum()),
        "load_days": int((df["load"] > 0).sum()),
    }

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-03-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--horizon", type=int, default=HORIZON)
    p.add_argument("--mode", default="last", choices=["last", "flat"])
    p.add_argument("--save", action="store_true", help="写 artifacts/model.pkl（默认不写）")
    args = p.parse_args()
    print(json.dumps(run(args.start, args.end, args.window, args.mode,
                         args.horizon, args.save),
                     ensure_ascii=False, indent=2, default=str))
