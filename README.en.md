# LeaderCoach

[![English](https://img.shields.io/badge/English-current-blue)](README.en.md)
[![中文](https://img.shields.io/badge/%E4%B8%AD%E6%96%87-switch-red)](README.md)

A local-first multi-sport training engine. Garmin data is imported into a local
database; deterministic code computes load, recovery and today's training forecast;
the engine returns today's session. The LLM only performs adjustment and explanation —
it does not take part in runtime computation.

**Positioning: built for professional athletes and their coaching staff.**
Inspired by the Chinese male track and field athlete Wu Xiangdong.

> Terminology: **training forecast** (`training_forecast`, items G1-G10) is the set of
> situations that may call for a change today, not a safety review; **logging** covers daily
> subjective state and how consistently it is recorded; **training plan** replaces the earlier
> "prescription" wording. The database column `gates_triggered` is a legacy name whose meaning is
> the training forecast; it is kept only for compatibility with older rows.

![Training load vs HRV deviation](assets/load_vs_hrv.png)

> Single-subject real data. The x-axis is a relative day index and the y-axis is
> normalized; dates and absolute values are hidden.

## Cross-check against Sigma (2026-11-28)

Sigma is the most complete model in this class (VDOT, five zones, load levels, recovery hours),
and it does show conclusions to the user. The difference is not feature count but whether a
conclusion can be **recomputed**.

**Zones are anchored on lactate threshold, not on max HR.**

![HR zones anchored on LTHR](assets/vs_sigma/01_hr_zone_anchoring.png)

%HRmax assumes every athlete's threshold sits at the same fraction; LT2 actually spans
80–98% HRmax across runners, i.e. ~35 bpm. Sigma exposes three zone models but defaults to
%max HR and does not appear to feed zones into prescriptions; LeaderCoach defaults to %LTHR
and feeds the zone shares into `intensity_domain` and template validation.

**Changing the anchor makes the intensity structure interpretable.**

![Intensity structure before/after](assets/vs_sigma/02_intensity_structure.png)

Same 306 runs / 175 h: time above threshold drops from 56% to 14.4%.

**Load is reported as a number, not a verdict.**

![Load: recomputable numbers](assets/vs_sigma/04_load_quantified.png)

Same sessions: the vendor metric gives 386 vs 373 (indistinguishable) and cannot explain
Sigma's "moderate vs high"; Banister TRIMP 183 vs 246 can. We can recompute their qualitative
verdict into numbers — not the other way round. The pace anchor is likewise an interval,
VDOT **55.0 (51.0–58.6)**, not a single point.

Auditability table: [`assets/vs_sigma/05_auditability.png`](assets/vs_sigma/05_auditability.png).

Honest limits: LTHR 181 is still a T1 historical estimate (no 30-min TT), and our VDOT has an
explicit evidence conflict; consumer usability is Sigma's win.

Reproduce: `python -m scripts.make_sigma_comparison --split` (requires a local database).

## How the data capability evolved

Collection was opened in stages, not all at once:

- The first version read only activity summaries and a few daily metrics (sleep duration, HRV,
  resting HR, average stress) so the data -> engine -> session loop could be validated with a
  small task load.
- As the storage layer, parsers and validation grew, collection expanded to every read-only plugin
  tool and added the sleep-stage timeline, overnight series, activity splits and official training
  metrics.
- Early notes in `docs/` therefore say "only activities" or "0 days of sleep"; that was true then.
  The data table in this README and `store_ext.stats()` are the current source of truth.

## Architecture

| Layer | Location | Role |
|---|---|---|
| Acquisition | `ingest/` | Garmin plugin MCP, FIT/CSV parsing, weather |
| Observation | `ml/features.py`, `core/daily.py` | Daily panel, HRV deviation, CTL/ATL/TSB, ACWR |
| Models | `ml/` | Ridge / GBM, walk-forward; research prototype |
| Control | `core/engine.py`, `core/templates.py` | G1–G10 gates, T1–T6 templates |
| Explanation | `coach/` | LLM performs adjustment and explanation only |

## Data

- Activities: Garmin FIT / CSV;
- Daily physiology: HRV, sleep, resting heart rate, stress;
- Labels: daily subjective state + post-session RPE/Feel;
- Weather: Open-Meteo (optional).

### Full Garmin plugin collection (v1.8)

`python main.py sync` and the MCP `sync_garmin` tool now default to
**`ingest/plugin_full.py`**, which calls every read-only plugin tool and archives the
raw responses (gzip) under `archive/plugin_raw/`:

| Category | Tool | Stored in |
| --- | --- | --- |
| Activities | `get_garmin_activities` (full detail) | `activities` (HR zones, training effect, official load, gait) |
| Sleep | `get_garmin_sleep` | `daily_metrics` (duration, stages, sleep start/end) |
| Sleep stages | SDK `getSleepData` via `ingest/_sdk_sleep_probe.js` | `sleep_stages` timeline + `sleep_series` (night HR/stress/body battery/HRV/respiration) |
| HRV | `get_garmin_hrv` / `_summaries` | `hrv_readings` (5-min readings) + `garmin_metrics` |
| Stress / body battery | `get_garmin_stress` / `_summaries` / `get_garmin_body_battery` | `stress_series`, `body_battery_series` |
| Training | readiness / training status / load balance / max metrics / race predictions | `garmin_metrics` + `official_snapshot` |
| Splits | local FIT laps / 1-km splits | `activity_splits` |

- Raw payloads are stored per `tool/date.json.gz` (the same key is refreshed on later runs);
  replay them with `python -m ingest.plugin_full --replay` after parser changes.
- Backfill historically in month-sized chunks (one call may span at most 31 days):
  `python -m ingest.plugin_full --start 2026-06-01 --end 2026-06-30`.
- Garmin official metrics are an isolated reference layer and never feed the computed readiness.
- The previous minimal path remains available: `python main.py sync --legacy`
  or `sync_garmin(full=False)`.

### Availability depends on device settings (measured on this account)

| Data | Measured coverage | Note |
| --- | --- | --- |
| Sleep summary + sleep window | from 2026-03-11 | earlier responses carry no stage timeline |
| Sleep-stage timeline + night series | **from 2026-06-01** | SDK returns `sleepLevels` / HR / stress series only for recent dates |
| HRV 5-min readings | from ~June, 125/149 days | some nights return an empty array |
| Stress / body-battery series | **from 2026-06-01** | earlier days carry daily averages only |
| Training status / load balance / race predictions | from 2026-03-11 | |
| Full activity detail | latest ~100 activities | the plugin does not filter activities by date, so backfill cannot reach older ones |

### Subjective input and the "default fill" convention

- `log_subjective`'s `sleep_feel` (1-5) keeps its own weight as the subjective term.
- **A derived default may be stored** when the user does not dispute the predicted
  awake state: fill it from the sleep engine's prediction (duration, regularity,
  efficiency vs. the athlete's own reference) and mark `note` with `source: derived`.
  When the user objects, overwrite it and keep the predicted value for later comparison.
- Personal sleep need defaults to **7.5 h** in the athlete profile and is meant to be set
  per athlete at onboarding; see the sleep-state section above.
- This prevents the subjective pillar from silently disappearing on unfilled days, but the
  subjective term remains a correction term: it never replaces objective sleep metrics and is
  never the sole basis for a training gate.

### Sleep-state score (v1.9)

The sleep module does not predict sleep. It turns last night into **how recovered you are today**,
which then feeds the day's plan. Implementation: `core/sleep_health.py`; results are stored in
`garmin_metrics` (`sleep_state_score` plus per-dimension values).

Six dimensions (0-100, weighted):

| Dimension | Basis | Weight |
| --- | --- | --- |
| duration | deviation from the athlete's **personal sleep need** + 7-day sleep debt | 0.25 |
| regularity | Sleep Regularity Index across adjacent nights (5-min epochs); midpoint SD fallback | 0.25 |
| timing | sleep midpoint vs the personal 28-day median | 0.10 |
| efficiency | total sleep / time in bed | 0.15 |
| stability | WASO, awakenings, stage transitions per hour | 0.15 |
| subjective | `sleep_feel` 1-5; derived from objective terms when missing (marked `derived`) | 0.10 |

**Personal sleep need is a fixed quantity set at onboarding**: `athlete_profile.sleep_need_h`
(currently **7.5 h** for this athlete). Every athlete sets their own value; the
`sleep.personal_need_h` config entry is only a fallback. The AASM 7-9 h range is used as a lower
reference bound and never overrides the personal value.

Wiring:

- The sleep pillar uses `sleep_state_score` instead of the old absolute-hours interpolation
  (falls back automatically when the score is unavailable).
- Observation result (153 days, June-October): **11 days** met the `min(p10, 60)` condition,
  0 days were enforced (`sleep_g8_enforced` stayed 0). Those days become the candidate sample for
  later validation.
- Training forecast item G8 defaults to **observation mode** (`sleep.g8_mode = "observe"`):
  it triggers when `sleep score < min(personal 28-day p10, absolute floor 60)`, and only records
  `sleep_g8_triggered` plus the threshold in `garmin_metrics` and the brief. It does **not**
  change the day's plan. Set `g8_mode = "enforce"` to actually remove the quality session; without
  a score it falls back to the absolute `sleep_hours_floor`. Observation is the default because
  the score shows almost no predictive power for same-day performance here (see below), so the
  project first collects evidence on which days enforcement would have hit.
- Stage breakdown (deep/light/REM) only informs night stability and explanations. It never
  triggers an adjustment on its own, because wrist-worn staging error is substantial.

### Current validation (descriptive, not causal)

153 days between June and October have a sleep score (mean 79.3, SD 10.7):

| Comparison | r | n |
| --- | --- | --- |
| Same-day activity RPE | 0.09 | 130 |
| Same-day Feel | -0.12 | 128 |
| Run speed per heart beat | -0.09 | 175 |
| Next-day HRV | 0.05 | 124 |

**In this dataset the sleep score has essentially no linear predictive power for same-day
perceived exertion or performance.** This matches the project's earlier negative results (training
load adds ~0 incremental R^2 for the sleep state score) and the literature showing weak sleep-HRV coupling. The
score is therefore used only as a conservative exclusion rule (no quality work after a very poor
night), never as a positive reason to add load. Validating it properly needs performance anchors
such as heart-rate drift at fixed pace or time trials.

## Privacy

This repository contains **framework code only**, with no personal data:

- Not included: FIT files, CSV exports, databases, backups, athlete profile,
  race results, dates, or physiological values;
- The figure uses single-subject real data, but dates and absolute values are hidden;
- Full data can be shared separately after contacting the author.

## Results

### 1. Transition model (next-day HRV): the baseline ladder

**2026-11-30, n=215 transitions, expanding walk-forward, 4 folds, 14-day embargo, 7-day block paired bootstrap.**

| Model | Features | R² | MAE | ΔR² vs AR(1) |
|---|---:|---:|---:|---|
| B0 fold-train mean | 0 | −0.013 | 13.26 | — |
| **B1 AR(1)** (yesterday only) | 1 | **+0.137** | 11.90 | reference |
| Ridge (4 theory-driven cols) | 4 | +0.126 | **11.61** | −0.010 [−0.092, +0.089] |
| Ridge (18 cols, old spec) | 18 | −0.571 | 16.28 | −0.253 [−0.479, −0.093] |

1. **The R² pass mark is not 0, it is 0.137.** Overnight HRV is strongly autocorrelated;
   yesterday's value is already a strong predictor. "R² < 0" means "worse than a one-line
   straight line", not "worse than guessing the mean".
2. **R² falls monotonically with feature count**: 18 → 4 columns cuts MAE by **29%**
   and lifts R² from −0.571 to +0.126. This is not a capacity problem; it is what
   215 samples / 18 features must do (first fold has 51 training rows, R²=−3.55).
3. **No feature beats AR(1)**: every ΔR² 95% CI crosses zero, ≤1/4 folds improve.
   The load coefficient is t=1.32 (p=0.19) after controlling for AR(1) —
   **neither causal nor evidence of reverse causation**.

### 2. Ceiling: R² for this task maxes out at 0.34, not 1

Decompose overnight HRV into latent state + measurement noise; the autocorrelation
sequence yields:

| Quantity | Estimate | Meaning |
|---|---:|---|
| φ | ≈0.80 | natural decay of the state |
| **γ** | **≈0.51** | **only ~half of overnight HRV variance is reliable signal** |

So the absolute ceiling at horizon h is `γ·φ^(2h)`:

| Horizon | Ceiling | This implementation |
|---|---:|---:|
| h=1 | **0.30 – 0.34** | 0.138 |
| h=3 | 0.14 – 0.15 | −0.027 |
| h=7 | 0.03 | −0.066 |

Even with a perfect measurement of tonight's latent state, next-day R² cannot reach 0.34.
The goal is therefore not to maximise R², but to **take all of what is reachable
and say clearly what is not**.

### 3. R² can be manufactured up to 0.625 — and it buys nothing

| Manipulation | R² | Information |
|---|---:|---|
| Target → 3-day rolling mean | **+0.625** | none |
| Target → 7-day rolling mean | +0.328 | none |
| Mask hard samples in train *and* test | +0.198 | none |
| **True next-day HRV (the only honest spec)** | **+0.138** | — |

None of the three changes a single line of the model. This is why the project writes
criteria first, reports **ΔR²**, and ships the baseline ladder as code:
**the first question about any R² is not "how high", but "what are the numerator and denominator".**

### 4. Decision framing: first genuine win over the existing engine

Point forecasts do not buy decisions. Ranking "will tomorrow be a red day (`hrv_dev < −15`)":

| Score | Red-day AUROC | AP |
|---|---:|---:|
| Existing pillar readiness | 0.662 | 0.349 |
| Ridge (4 cols) | 0.677 | 0.465 |
| **AR(1) + right-tail winsorising (this implementation)** | **0.741** | **0.466** |

Choosing the threshold by cost ratio k (missing one red day = k wasted easy days):

| Policy | k=3 | k=5 | k=10 |
|---|---:|---:|---:|
| Do not downgrade | 81 | 135 | 270 |
| **Downgrade when prediction < −6** | **59** | **93** | 178 |

**−31% at k=5, −34% at k=10. Same data, zero new samples.**

One necessary clarification: **a shrunk point prediction must not be compared against
the observed threshold ±15.** Shrinkage caps the prediction at −12.9%, so applying ±15
recovers **0 of 27** red days. Convert to `P(red) = Φ((−15 − pred)/residual SD)`
and set the threshold by cost ratio instead.

### 5. Other findings

- Multi-step roll-out of the world model dies at h=3 (R² from +0.126 to −0.027), and this is
  an autocorrelation property: changing the target, the state space, the parameters, or the
  metric all fail to recover it;
- Conclusion: **the bottleneck is causal identification and data structure, not model capacity.**

Historical spec (2026-10-20, n=175): Ridge MAE 13.711 / R² −0.248;
GBM 15.316 / −0.454. **Superseded by the numbers above**; cite with the version.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-ml.txt

# 1) Install the Garmin plugin (MIT, not bundled with this repo)
npm i -g dsh-plugin-garmin-connect

# 2) Point to the plugin via environment variables (never hard-code paths)
$env:GARMIN_PLUGIN_MCP_JS  = "<plugin-dir>\lib\mcp.js"
$env:GARMIN_PLUGIN_SESSION = "<plugin-session-file>"
$env:GARMIN_PLUGIN_NODE    = "node"

# 3) Initialize, sync, and get today's session
python main.py init
python main.py sync --days 60
python main.py today
```

## Layout

```
core/       Engine: load, recovery, gates, template selection
ingest/     Acquisition: plugin bridge, FIT/CSV, weather
ml/         Models: features, baselines, transition, exposure, anchors
templates/  T1–T6 templates
db/         schema.sql / seed.sql
mcp_server/ MCP tools
coach/      Prompt templates
tests/      Engine and schema tests
```

## Changelog

- 2026-10-27 (v1.10): G8 moved to observation mode - triggers when
  `sleep score < min(personal 28-day p10, 60)`, records only, never changes the plan;
  `sleep.g8_mode="enforce"` enables the actual block.
- 2026-10-27 (v1.9): sleep-state score (`core/sleep_health.py`), personal sleep need (7.5 h,
  set per athlete), sleep pillar and G8 driven by the score; terminology pass (training
  forecast / logging / training plan).
- 2026-10-27 (v1.8): full read-only plugin collection by default (raw gzip archive, sleep-stage timeline, HRV/stress/body-battery series, activity splits); `core/store_ext.py` extension tables; new `get_sleep_detail` tool.

- 2026-10-23: added `sync_garmin` (sync inside MCP); single-day HRV drop gates G4b/G4c with a user-chosen action; dual baseline (rolling-14 + Garmin reference).
- 2026-10-21: first public release.

## License

- Project code: MIT, see `LICENSE`;
- Third-party components and references: see `THIRD_PARTY_NOTICES.md`;
- Raw Garmin data is not distributed with this repository; users collect their own.
