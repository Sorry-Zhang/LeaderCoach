from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULTS: dict = {
    "paths": {
        "db": "db/coach.db",
        "fit_archive": "archive/fit",
        "backup_dir": "backup/",
        "fit_import_dir": "",
        "csv_import_dir": "",
    },
    "garmin_plugin": {
        "node": "node",
        "mcp_js": "",
        "session": "",
        "username": "",
        "region": "cn",
        "account": "personal-cn",
        "fit_dir": "data/garmin_fit",
        "raw_dir": "archive/plugin_raw",
        "full_sync": True,
        "replay_raw_each_sync": False,
        "request_timeout_s": 120,
    },
    "weather": {
        "provider": "open-meteo",
        "enabled": False,
        "lat": 39.90,
        "lon": 116.40,
        "cache_hours": 3,
        "timeout_s": 10,
    },
    "notify": {
        "channel": "toast",
        "ntfy_topic": "REPLACE_WITH_RANDOM_24CHAR",
        "quiet_hours": ["22:30", "07:00"],
    },
    "logging": {
        "l1_subjective_days": 2,
        "l2_subjective_days": 4,
        "l3_subjective_days": 7,
        "l1_sync_fail_days": 1,
        "l2_sync_fail_days": 2,
        "weight_gap_days": 10,
    },
    "confirm": {"code_length": 4, "ttl_seconds": 300, "max_attempts": 3},
    "llm": {"model_path": "local://", "context_window": 32768, "temperature": 0.4},
    "mcp": {"transport": "stdio"},
    # 数据源隔离：不同设备的 HRV/静息心率定义不同，基线必须分开算。
    # active 决定 get_daily_brief / 训练预测读哪个源；换设备时改这一行，
    # 不自动推断（两台设备同时戴会一天一个口径）。
    "source": {"active": "garmin"},
    "load": {
        "k_bridge_default": 2.6,
        "mismatch_tol": 0.40,
        "luteal_mismatch_tol": 0.50,
    },
    "fitness": {
        "tau_ctl": 42,
        "tau_atl": 7,
        "tsb_soft_gate": -100,
        "tsb_hard_gate": -170,
        "chronic_floor_acwr": 200,
        # 单日负荷上限 = chronic_load × 该比例。模板里单节质量课/长距离占周量的
        # 21.3%/18.7%，双课日可达 25%，即「周量/7 的 1.5–1.8 倍」。原来取 1.3，
        # 等于把模板自己的设计判成超限（save_week_plan 必被 R1 REJECT）。
        "r1_daily_cap_ratio": 2.0,
    },
    "acwr": {"green": [0.8, 1.3], "freeze_threshold": 1.5},
    # 心率五区口径。lthr（乳酸阈心率）= Friel 跑步五区，是默认；
    # hrmax 是旧口径，只为对比保留。改口径后运行 `python main.py zones --apply`
    # 会按新边界重算历史活动的区内占比与强度域。
    "hr_zones": {
        "model": "lthr",
        "lthr_lower": [0.65, 0.85, 0.90, 0.95, 1.00],
        "hrmax_lower": [0.50, 0.60, 0.70, 0.80, 0.90],
        "lthr_from_hrmax": 0.89,   # 无分段数据时的兜底比例（会在输出里标为估计）
        "estimate_top_n": 3,       # 估计 LTHR 时取最高的 N 个 20 min 窗口
    },
    "readiness": {
        "weights": {"hrv": 0.25, "tsb": 0.25, "sleep": 0.20, "rhr": 0.15, "subjective": 0.15},
        # 支柱数少于这个值就不给准备度分数。单支柱（典型是 CTL/ATL=0 时的 TSB=0）
        # 会被插值成 75 分，看起来像「状态不错」，其实是凭空值。
        "min_pillars": 2,
    },
    # 冷启动门控（core/onboarding.py）：档案/基线不足时拒绝排课
    "onboarding": {
        # 至少要几个「有负荷的训练日」才允许排课（CTL 才有意义）
        "min_baseline_days": 7,
    },
    "sleep": {
        # 个人每晚睡眠需要量（h）。运动员在初始化档案时按自身情况设定；
        # 这里的值只在档案未设置时兜底。AASM 的 7–9 h 仅作下限参考。
        "personal_need_h": 7.5,
        "aasm_floor_h": 7.0,
        "quality_floor": 45,
        "baseline_days": 28,
        "weights": {
            "duration": 0.25, "regularity": 0.25, "timing": 0.10,
            "efficiency": 0.15, "stability": 0.15, "subjective": 0.10,
        },
        # G8 睡眠预测项：默认只观察、不拦截训练。
        # observe = 只记录“若启用会不会触发”，enforce = 真正取消当天质量课。
        # 触发条件：睡眠状态分 < min(个人 p10, absolute_floor)
        "g8_mode": "observe",
        "g8_absolute_floor": 60.0,
        "g8_use_personal_p10": True,
        "g8_p10_window_days": 28,
        "g8_p10_min_days": 7,
    },
    # 校验器阈值（可调，不写死在引擎里）
    "validation": {
        # 低强度时间占比目标，按周预算分档（极化模型：量越大，低强度占比要求越高）。
        # 只统计耐力项目（run_family）——攀岩/力量不在极化分布的讨论范围内。
        # [[周预算上限, 目标占比], ...]
        "low_intensity_time_targets": [[600, 0.65], [1200, 0.70],
                                       [2000, 0.75], [100000, 0.80]],
        # 单日负荷不得超过周预算的这个比例（R1 的预算口径）。
        # 低量周里「一次长距离占掉半周」是正常的，45% 是能容纳长距离、
        # 又能拦住「一天把整周量跑完」的上限。
        "max_day_share_of_week": 0.45,
    },
    "training_forecast": {
        "hrv_dev_threshold": -15,
        "hrv_persist_days": 2,
        "hrv_single_drop_down": -25,
        "hrv_single_drop_easy": -35,
        "luteal_persist_days": 3,
        "rhr_dev_threshold": 10,
        "rhr_persist_days": 2,
        "sleep_hours_floor": 5,
        "readiness_easy_floor": 40,
        # G11 主观强度残差（详见 core/rpe_residual.py）
        "rpe_residual_enabled": True,
        "rpe_residual_n_min": 40,
        "rpe_residual_window": 3,
        # 端点（1/10）是类别不是区间端点，拟合时排除；阈值按剔除后端口的分布定
        "rpe_residual_exclude_ends": True,
        "rpe_residual_high": 1.5,
        "rpe_residual_low": -1.5,
        "rpe_residual_mode": "observe",
    },
    "cycle": {"enabled": True, "amenorrhea_days": 45, "cycle_anomaly_days": 7},
    "reds": {
        "weight_drop_pct": 5,
        "weight_baseline_window_d": 30,
        "hrv_dev_persist_days": 7,
        "rhr_dev_persist_pct": 8,
        "protein_g_per_kg": [1.8, 2.2],
        "load_reduction_pct": [20, 30],
    },
    "learning": {
        "calibration_n_min": 60,
        "calibration_move_cap_pct": 20,
        "calibration_confirm_months": 2,
        "k_bridge_n_min": 40,
        "k_bridge_r2_min": 0.5,
        "phase_effect_min_cycles": 2,
        "weather_sensitivity_enabled": False,
    },
    "templates": {
        "version": "1.0",
        "block_length_weeks": 4,
        "progression_step": [1.05, 1.08],
        "deload_reduction": [0.30, 0.40],
        "taper_window_days": [7, 10],
        "completion_t2_threshold": 0.90,
        "completion_t1_threshold": 0.75,
        # 每周质量课次数下限：T1_base 只给 1 次，而「抬速度上限」需要 ≥2（见 H-011）
        "quality_per_week": 2,
        # warmup（数据不足 28 天）期间的周预算基准：用近 N 天的观测周量
        # 代替 7×CTL——CTL 从 0 爬升期间会严重低估用户已经在做的量
        "warmup_budget_window_days": 28,
        "slot_au_band_pct": 15,
        "slot_rpe_band": 1,
        "t4_soft_budget": [0.70, 0.80],
        "t4_hard_budget": [0.50, 0.60],
        "t6_budget": [0.70, 0.80],
    },
}

def _deep_merge(base: dict, override: dict) -> None:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


# 旧版配置用 [gates] + “*_gate” 命名；读入时迁移到 [training_forecast]
_LEGACY_FORECAST = {
    "hrv_dev_gate": "hrv_dev_threshold",
    "hrv_gate_persist_days": "hrv_persist_days",
    "luteal_gate_persist_days": "luteal_persist_days",
    "rhr_dev_gate": "rhr_dev_threshold",
    "rhr_gate_persist_days": "rhr_persist_days",
    "sleep_min_for_quality": "sleep_hours_floor",
}


def _migrate_legacy(data: dict) -> None:
    legacy = data.pop("gates", None)
    if isinstance(legacy, dict):
        target = data.setdefault("training_forecast", {})
        for old, new in _LEGACY_FORECAST.items():
            if old in legacy and new not in target:
                target[new] = legacy[old]
        for key, value in legacy.items():
            if key not in _LEGACY_FORECAST and key not in target:
                target[key] = value


def load_config(path: str = "config.toml") -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path)
    if not p.is_absolute():
        cwd_candidate = (Path.cwd() / p).resolve()
        root_candidate = (Path(__file__).resolve().parent.parent / p).resolve()
        p = cwd_candidate if cwd_candidate.exists() else root_candidate
    if p.exists():
        with p.open("rb") as f:
            data = tomllib.load(f)
        _migrate_legacy(data)
        _deep_merge(cfg, data)
    cfg["_root"] = str(p.resolve().parent)
    return cfg

def get(cfg: dict, dotted: str, default=None):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node

def resolve(cfg: dict, rel: str) -> Path:
    p = Path(rel)
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    return p
