"""core/environment.py 的锚点测试。

锚点值来自文献与物理常数（见 docs/altitude_weather_effects.md），
不是从本库数据拟合出来的——目的是一旦公式被改动就立刻报警。
"""
from __future__ import annotations

import pytest

from core.environment import (
    HA_HR_DROP,
    K_H_DEFAULT,
    TCR_BPM_PER_C,
    VO2_LOSS_PER_KM,
    EnvContext,
    ha_hr_offset,
    heat_dose,
    hr_for_pct_hrmax,
    hr_max_at,
    hr_thermal_bpm,
    pace_penalty_peronnet_pct,
    pct_hrmax,
    pio2_mmhg,
    pio2_rel,
    pressure_hpa,
    relative_humidity,
    vapor_pressure_kpa,
    vo2max_penalty_pct,
)


def test_pressure_at_sea_level():
    assert pressure_hpa(0) == pytest.approx(1013.25, abs=0.01)


def test_pressure_known_values():
    # 标准大气：800 m ≈ 921 hPa，2400 m ≈ 756 hPa（多巴 2366 m ≈ 759.5）
    assert pressure_hpa(800) == pytest.approx(920.8, abs=0.5)
    assert pressure_hpa(2400) == pytest.approx(756.3, abs=0.5)
    assert pressure_hpa(2366) == pytest.approx(759.5, abs=0.5)


def test_pio2_decreases_monotonically():
    hs = range(0, 5000, 100)
    vals = [pio2_mmhg(h) for h in hs]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_pio2_sea_level_matches_textbook():
    # 0.2093 × (760 − 47) ≈ 149 mmHg
    assert pio2_mmhg(0) == pytest.approx(149.2, abs=0.5)


def test_taiyuan_household_altitude():
    """太原主场 835 m：VO2max −3.4%、PIO2 −10%——不是"可忽略"。"""
    assert vo2max_penalty_pct(835) == pytest.approx(-3.37, abs=0.01)
    assert pio2_rel(835) == pytest.approx(0.899, abs=0.002)


def test_vo2max_penalty_starts_at_300m():
    assert vo2max_penalty_pct(300) == 0.0
    assert vo2max_penalty_pct(100) == 0.0
    # 斜率 6.3%/1000 m
    assert vo2max_penalty_pct(1300) == pytest.approx(-VO2_LOSS_PER_KM, abs=1e-9)


def test_hr_max_unchanged_below_onset():
    assert hr_max_at(800, 194) == 194.0
    assert hr_max_at(1000, 194) == 194.0


def test_hr_max_decreases_above_onset():
    assert hr_max_at(2400, 194) == pytest.approx(194 - K_H_DEFAULT * 14, abs=1e-9)
    assert hr_max_at(2400, 194) < hr_max_at(1500, 194)


def test_pct_hrmax_roundtrip():
    for h in (0, 835, 1890, 2400):
        for hr in (140.0, 172.0, 190.0):
            p = pct_hrmax(hr, h, 194)
            assert hr_for_pct_hrmax(p, h, 194) == pytest.approx(hr, abs=1e-9)


def test_same_hr_higher_pct_at_altitude():
    """同一心率在高原上占 %HRmax 更高——分区语义会漂移。"""
    assert pct_hrmax(172, 2400, 194) > pct_hrmax(172, 835, 194)
    assert pct_hrmax(172, 2400, 194) == pytest.approx(91.0, abs=0.1)


def test_peronnet_is_a_different_ruler():
    """Péronnet 与 Wehrlin 在 2000 m 处差约 4 倍，绝不能混用。"""
    assert pace_penalty_peronnet_pct(2000) == pytest.approx(2.64, abs=0.01)
    assert abs(vo2max_penalty_pct(2000)) > 4 * pace_penalty_peronnet_pct(2000)
    assert pace_penalty_peronnet_pct(800) == 0.0


def test_humidity_from_dewpoint():
    # 25°C / 露点 12°C ≈ 44% RH
    assert relative_humidity(25, 12) == pytest.approx(44.3, abs=0.5)
    assert relative_humidity(20, 20) == pytest.approx(100.0, abs=0.5)


def test_vapor_pressure_increases_with_dewpoint():
    assert vapor_pressure_kpa(25, 25) > vapor_pressure_kpa(25, 10)
    assert vapor_pressure_kpa(25, 25) == pytest.approx(3.17, abs=0.02)


def test_thermal_cardiac_reactivity():
    # 核心温 +0.5°C → +20 bpm（系数 40 bpm/°C）
    assert hr_thermal_bpm(0.5) == pytest.approx(0.5 * TCR_BPM_PER_C, abs=1e-9)
    assert 39.0 <= TCR_BPM_PER_C <= 41.0


def test_heat_dose_and_acclimation_direction():
    assert heat_dose(30, 1.5) == pytest.approx(7.5)
    assert heat_dose(20, 2.0) == 0.0          # 低于 25°C 阈值
    assert ha_hr_offset(0) == 0.0
    assert HA_HR_DROP[0] <= ha_hr_offset(500) <= HA_HR_DROP[1]
    # 剂量越大越接近上限（单调、饱和）
    assert ha_hr_offset(120) < ha_hr_offset(30)


def test_env_context_summary():
    e = EnvContext(altitude_m=2400, temp_c=18, dew_c=6, heat_dose_14d=0)
    s = e.summary(hr_max_0=194)
    assert s["vo2_penalty_pct"] == pytest.approx(-13.23, abs=0.01)
    assert s["hr_max_here"] == pytest.approx(hr_max_at(2400, 194), abs=1e-9)
    assert s["vapor_kpa"] is not None
    assert s["ha_hr_offset"] == 0.0


def test_env_context_handles_missing_weather():
    e = EnvContext(altitude_m=835)
    s = e.summary(hr_max_0=194)
    assert s["vapor_kpa"] is None
    assert s["ha_hr_offset"] is None
