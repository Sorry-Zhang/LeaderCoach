from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_MAP = {"adaptation": 0, "fatigue": 1, "overtraining_risk": 2}
LABEL_NAMES = {0: "adaptation", 1: "fatigue", 2: "overtraining_risk"}

def labels_from_subjective(df: pd.DataFrame) -> pd.Series:
    raw = []
    for _, r in df.iterrows():
        so, sf = r.get("soreness"), r.get("sleep_feel")
        rd, fd = r.get("rpe_day"), r.get("feel_day")
        if not (pd.isna(so) and pd.isna(sf)):
            if (not pd.isna(so) and so >= 6) or (not pd.isna(sf) and sf <= 2):
                raw.append("fatigue")
            else:
                raw.append("adaptation")
            continue
        if rd is not None and not pd.isna(rd):
            if rd >= 8 or (fd is not None and not pd.isna(fd) and fd <= 1):
                raw.append("fatigue")
            elif rd <= 5:
                raw.append("adaptation")
            else:
                raw.append(None)
        else:
            raw.append(None)
    raw = pd.Series(raw, index=df.index, dtype=object)
    fatigue_flag = pd.to_numeric(
        raw.map(lambda x: 1 if x == "fatigue" else (0 if x == "adaptation" else np.nan)),
        errors="coerce")
    # 第三类只用「标签自身的历史」判定，**不使用任何 FEATURES 里的列**。
    # 旧规则用了 hrv_dev_m7 / rhr_dev_m7，而这两列同时是模型输入 → 标签-特征同源泄漏，
    # 会让第三类指标虚高。见 docs/eval_protocol.md §1。
    sustained5 = fatigue_flag.rolling(5, min_periods=3).sum() >= 3
    sustained14 = fatigue_flag.rolling(14, min_periods=8).sum() >= 9
    ot = sustained5 & sustained14 & (fatigue_flag == 1)
    raw = raw.where(~ot.fillna(False), "overtraining_risk")
    return raw.map(LABEL_MAP).astype("Int64")


def labels_horizon(label: pd.Series, horizon: int = 1) -> pd.Series:
    """把标签移到 t+horizon（协议默认 1）：t 日收盘的输入 → 次日状态。"""
    return label.shift(-horizon)

def make_windows(df: pd.DataFrame, feature_cols: list[str], window: int = 14):
    """旧接口（保留兼容）：标签与窗口终点同日。新代码请用 make_windows_t1。"""
    Xs, ys, ds, _ = make_windows_at(df, feature_cols, window, horizon=0)
    return Xs, ys, ds


def make_windows_t1(df: pd.DataFrame, feature_cols: list[str], window: int = 14,
                    horizon: int = 1):
    """协议主用接口：窗口终点为 t，标签为 df['label'] 在 t+horizon。

    返回 (X, y, dates, t_index)：
      X         (n, window, n_features)
      y         次日标签（0/1；第三类当前不可用）
      dates     t+horizon 的日期字符串（评估按它排序/分组）
      t_index   t 在 df 中的位置（取当日可得基线与协变量用）
    """
    return make_windows_at(df, feature_cols, window, horizon=horizon)


def make_windows_at(df: pd.DataFrame, feature_cols: list[str], window: int = 14,
                    horizon: int = 1):
    y_all = df["label"]
    fv = df[feature_cols].to_numpy(dtype=float)
    Xs, ys, ds, pos = [], [], [], []
    for i in range(window - 1, len(df) - horizon):
        lab = y_all.iloc[i + horizon]
        if pd.isna(lab):
            continue
        Xs.append(fv[i - window + 1:i + 1])
        ys.append(int(lab))
        ds.append(df.index[i + horizon].strftime("%Y-%m-%d"))
        pos.append(i)
    return np.asarray(Xs), np.asarray(ys), ds, np.asarray(pos, dtype=int)

def walk_forward_folds(n: int, n_folds: int = 5):
    """已弃用（DEPRECATED）：按**下标**切分，无法表达 embargo，14 天窗口会泄漏。

    新代码请用 ml.protocol.expanding_date_folds（按日期 + embargo + 隔离断言）。
    保留此函数只为兼容旧脚本输出，勿在新分析中使用。
    """
    folds = []
    step = n // (n_folds + 1)
    for k in range(1, n_folds + 1):
        train_end = step * k
        test_end = min(n, step * (k + 1))
        if train_end >= test_end:
            continue
        folds.append((np.arange(0, train_end), np.arange(train_end, test_end)))
    return folds
