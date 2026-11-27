"""环境暴露的确定性换算：海拔 → 气压 → 吸入氧分压 → 能力惩罚；热 → 核心温 → 心率。

设计原则（与 docs/hr_zone_ml_charter.md 一致）：
  - 物理关系（气压、PIO2）**直接算**，不估；
  - 文献系数（VO2max 惩罚斜率、HRmax 海拔斜率）**显式作为先验参数**，可被数据更新；
  - 每个函数的返回值都带单位与适用区间，超区间时保留原式但由调用方标注"外推"。

依据见 docs/altitude_weather_effects.md。系数来源：
  - VO2max −6.3%/1000 m（从 300 m 起线性）：Wehrlin & Hallén 2006，个体 4.6–7.5%
  - HRmax 随缺氧下降，训练者从 ~1000 m 起显著：Mourot 2018（86 项研究汇总）、IJSM 2007
  - 热性心脏反应 ~40 bpm/°C 核心温：Kampmann & Bröde 2019（273 次气候舱实验）
  - 热习服下调心率截距 5–10 bpm：Périard/Racinais/Sawka 2015
"""

from __future__ import annotations

from dataclasses import dataclass

# ─────────────────────────── 海拔 ───────────────────────────

TAMB_300 = 300.0          # VO2max 惩罚的起点海拔（m）
VO2_LOSS_PER_KM = 6.3     # %/1000 m
VO2_LOSS_RANGE = (4.6, 7.5)

K_H_DEFAULT = 0.35        # HRmax 下降 bpm / 100 m（>1000 m 部分）
K_H_RANGE = (0.2, 0.6)    # 宽先验：文献只给"线性、个体差异大"，没有可直接抄的点估计
HRMAX_ONSET_M = 1000.0    # 训练者中 ΔHRmax 开始显著的海拔


def pressure_hpa(alt_m: float) -> float:
    """标准大气压。纯物理，不需要拟合。"""
    return 1013.25 * (1.0 - 2.25577e-5 * float(alt_m)) ** 5.25588


def pio2_mmhg(alt_m: float) -> float:
    """吸入氧分压。47 mmHg = 37°C 饱和水汽压。"""
    return 0.2093 * (pressure_hpa(alt_m) * 0.750062 - 47.0)


def pio2_rel(alt_m: float, ref_m: float = 0.0) -> float:
    """相对参考海拔的 PIO2 比例（1.0 = 同水平）。"""
    return pio2_mmhg(alt_m) / pio2_mmhg(ref_m)


def vo2max_penalty_pct(alt_m: float, slope: float = VO2_LOSS_PER_KM) -> float:
    """VO2max 的百分比损耗（负值）。线性，从 TAMB_300 起算。

    >>> round(vo2max_penalty_pct(835), 2)
    -3.37
    >>> vo2max_penalty_pct(200)
    0.0
    """
    h = float(alt_m)
    if h <= TAMB_300:
        return 0.0
    return -slope * (h - TAMB_300) / 1000.0


def hr_max_at(alt_m: float, hr_max_0: float, k_h: float = K_H_DEFAULT,
              onset_m: float = HRMAX_ONSET_M) -> float:
    """给定海平面（或常驻海拔）HRmax，推算某海拔下的 HRmax。

    `k_h` 是**先验参数**，不是实测常数：必须在高原现场做 TT 才能校准。
    """
    h = float(alt_m)
    if h <= onset_m:
        return float(hr_max_0)
    return float(hr_max_0) - k_h * (h - onset_m) / 100.0


def pct_hrmax(hr: float, alt_m: float, hr_max_0: float, k_h: float = K_H_DEFAULT) -> float:
    """某心率在**该海拔**下相当于多少 %HRmax（分母随海拔变化）。"""
    return 100.0 * float(hr) / hr_max_at(alt_m, hr_max_0, k_h)


def hr_for_pct_hrmax(pct: float, alt_m: float, hr_max_0: float,
                     k_h: float = K_H_DEFAULT) -> float:
    """要到达某个 %HRmax，在该海拔下心率应该是多少。

    与 `pct_hrmax` 互为逆函数。
    """
    return pct / 100.0 * hr_max_at(alt_m, hr_max_0, k_h)


def pace_penalty_peronnet_pct(alt_m: float) -> float:
    """Péronnet 口径的配速惩罚（阈值 800 m，2.2%/1000 m）。

    **注意**：这与 `vo2max_penalty_pct` 在 2000 m 处相差约 4 倍。
    一个量 VO2max 下限，一个量实际成绩补偿，不能混用。二手引用，用前回溯原文。
    """
    h = float(alt_m)
    return 0.0 if h <= 800.0 else 2.2 * (h - 800.0) / 1000.0


# ─────────────────────────── 热 ───────────────────────────

TCR_BPM_PER_C = 40.0        # 热性心脏反应：直肠温 +1°C → HR +~40 bpm（39–41）
TCR_RANGE = (39.0, 41.0)
Q10_VO2_PER_C = 0.07        # VO2 +约 7%/°C（Q10 ≈ 2）
HA_HR_DROP = (-10.0, -5.0)  # 热习服后同负荷心率下降区间（bpm）


def vapor_pressure_kpa(temp_c: float, dew_c: float) -> float:
    """由气温与露点算水汽压（kPa）。比相对湿度更适合进模型。

    Magnus 公式。
    """
    def e(t: float) -> float:
        return 0.6108 * 2.718281828 ** (17.27 * t / (t + 237.3))
    return e(float(dew_c))


def relative_humidity(temp_c: float, dew_c: float) -> float:
    """由气温与露点反算相对湿度（%），用于与设备读数交叉校验。"""
    def e(t: float) -> float:
        return 0.6108 * 2.718281828 ** (17.27 * t / (t + 237.3))
    return 100.0 * e(dew_c) / e(temp_c)


def hr_thermal_bpm(delta_core_c: float, tcr: float = TCR_BPM_PER_C) -> float:
    """核心温升高带来的心率增量。

    `delta_core_c` 是**核心温相对基线的变化**，不是气温。
    这个系数比"气温 1 bpm/°C"大一个数量级，所以核心温代理的质量决定模型上限。
    """
    return float(delta_core_c) * float(tcr)


def heat_dose(apparent_c, hours, threshold_c: float = 25.0) -> float:
    """单次热剂量：Σ max(0, 体感 − 阈值) × 小时。与 weather_exposure 表同口径。"""
    return max(0.0, float(apparent_c) - threshold_c) * float(hours)


def ha_hr_offset(heat_dose_14d: float, full_dose: float = 60.0) -> float:
    """热习服的粗略心率偏移（bpm）。剂量越大越接近 -10~-5 的上限。

    这是**弱先验**，不是文献点估计：文献给的是"5–14 天习服后同负荷 HR 降 5–10 bpm"，
    没有给出可积分的剂量–反应曲线。写成饱和形式只是为了方向正确、可被数据拉开。
    """
    if heat_dose_14d <= 0:
        return 0.0
    frac = 1.0 - 2.718281828 ** (-float(heat_dose_14d) / max(full_dose, 1e-6))
    return HA_HR_DROP[0] * frac


# ─────────────────────────── 复合 ───────────────────────────

@dataclass(frozen=True)
class EnvContext:
    """一次活动的环境快照。所有字段都可从 weather_hourly / FIT 直接填。"""
    altitude_m: float
    temp_c: float | None = None
    dew_c: float | None = None
    apparent_c: float | None = None
    heat_dose_14d: float | None = None
    ref_altitude_m: float = 0.0     # 常驻/常训海拔，用于算"离家多少米"

    @property
    def pio2_rel(self) -> float:
        return pio2_rel(self.altitude_m, self.ref_altitude_m)

    @property
    def vo2_penalty_pct(self) -> float:
        return vo2max_penalty_pct(self.altitude_m)

    @property
    def vapor_kpa(self) -> float | None:
        if self.temp_c is None or self.dew_c is None:
            return None
        return vapor_pressure_kpa(self.temp_c, self.dew_c)

    def summary(self, hr_max_0: float, k_h: float = K_H_DEFAULT) -> dict:
        return {
            "altitude_m": self.altitude_m,
            "pio2_rel": round(self.pio2_rel, 3),
            "vo2_penalty_pct": round(self.vo2_penalty_pct, 2),
            "hr_max_here": round(hr_max_at(self.altitude_m, hr_max_0, k_h), 1),
            "ha_hr_offset": (round(ha_hr_offset(self.heat_dose_14d), 1)
                             if self.heat_dose_14d is not None else None),
            "vapor_kpa": (round(self.vapor_kpa, 2) if self.vapor_kpa is not None else None),
        }


def _selftest() -> None:
    assert abs(pressure_hpa(0) - 1013.25) < 0.1
    assert 920 < pressure_hpa(800) < 922, pressure_hpa(800)
    # PIO2 单调下降
    prev = pio2_mmhg(0)
    for h in range(100, 5000, 100):
        cur = pio2_mmhg(h)
        assert cur < prev, (h, cur, prev)
        prev = cur
    assert round(vo2max_penalty_pct(835), 2) == -3.37
    assert vo2max_penalty_pct(200) == 0.0
    assert round(vo2max_penalty_pct(2400), 2) == -13.23
    assert hr_max_at(800, 194) == 194.0
    assert abs(hr_max_at(2400, 194) - (194 - 0.35 * 14)) < 1e-9
    # 互逆
    for h in (0, 835, 2400):
        hr = 172.0
        p = pct_hrmax(hr, h, 194)
        assert abs(hr_for_pct_hrmax(p, h, 194) - hr) < 1e-9
    # 高原上同一心率的 %HRmax 更高
    assert pct_hrmax(172, 2400, 194) > pct_hrmax(172, 835, 194)
    # 湿度反算：25°C / 露点 12°C ≈ 44% RH（e(12)=1.40 kPa, e(25)=3.17 kPa）
    assert 43 < relative_humidity(25, 12) < 45, relative_humidity(25, 12)
    assert 99 < relative_humidity(20, 20) < 101
    assert vapor_pressure_kpa(25, 25) > vapor_pressure_kpa(25, 10)
    # 热习服方向：负
    assert ha_hr_offset(0) == 0.0
    assert -10 <= ha_hr_offset(500) <= -5
    assert heat_dose(30, 1.5) == 7.5
    print("environment selftest OK")
    print("  PIO2: 0m %.1f / 835m %.1f / 2400m %.1f mmHg"
          % (pio2_mmhg(0), pio2_mmhg(835), pio2_mmhg(2400)))
    print("  VO2max 惩罚: 835m %.2f%% / 2400m %.2f%%"
          % (vo2max_penalty_pct(835), vo2max_penalty_pct(2400)))
    print("  同一 172 bpm 的 %%HRmax: 835m %.1f%% / 2400m %.1f%%"
          % (pct_hrmax(172, 835, 194), pct_hrmax(172, 2400, 194)))


if __name__ == "__main__":
    _selftest()
