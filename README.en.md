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
- Training forecast item G11 (subjective load residual) defaults to **observation mode**
  (`training_forecast.rpe_residual_mode`): it predicts RPE from `%HRR + breakpoint + duration +
  relative pace` and takes the actual − predicted residual. The residual is orthogonal to load
  by construction, so it measures "more tired than expected", not "how tired". High (≥ +1.5)
  flags under-recovery; low (≤ −1.5) is informational only and **never downgrades a session**.
  RPE=1/10 are excluded when fitting (the endpoints are categories: 17 of the 18 sessions rated
  RPE=10 had %HRR<0.85), which drops the residual SD from 2.44 to 1.51. See
  `docs/g11_rpe_residual.md`.
- Training forecast item G8 defaults to **observation mode** (`sleep.g8_mode = "observe"`):
  it triggers when `sleep score < min(personal 28-day p10, absolute floor 60)`, and only records
  `sleep_g8_triggered` plus the threshold in `garmin_metrics` and the brief. It does **not**
  change the day's plan. Set `g8_mode = "enforce"` to actually remove the quality session; without
  a score it falls back to the absolute `sleep_hours_floor`. Observation is the default so that
  evidence on which days enforcement would have hit can accumulate before deciding whether to
  remove quality sessions at all. Both hits and trigger logs stay in the local database; outputs
  are under "Results" below.
- Stage breakdown (deep/light/REM) only informs night stability and explanations. It never
  triggers an adjustment on its own, because wrist-worn staging error is substantial.

## Privacy

This repository contains **framework code only**, with no personal data:

- Not included: FIT files, CSV exports, databases, backups, athlete profile,
  race results, dates, or physiological values;
- The figure uses single-subject real data, but dates and absolute values are hidden;
- Full data can be shared separately after contacting the author.

## Results

Data through **2026-11-30**, **n=215**.

### 1. Transition model (next-day HRV): the baseline ladder

**n=215 transitions, expanding walk-forward, 4 folds, 14-day embargo, 7-day block paired bootstrap.**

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

### 2. Original model vs new version

Same model, same 4 folds, only the forecast target changes:

| Version | R² | MAE |
|---|---:|---:|
| Original model | 0.138 | 11.65 |
| New version | 0.625 | 6.04 |

R² rises from 0.138 to 0.625, MAE falls from 11.65 to 6.04.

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
coros_mcp/  COROS MCP (separate process, shares core/ and the same database)
scripts/    Standalone scripts: COROS auth, activity import, elevation backfill
coach/      Prompt templates
Knowledge_base/ Training knowledge base: 514 articles + 14 books (digests and chapter analyses)
tests/      Engine and schema tests
```

## Changelog

- 2026-12-03 (v1.19): first cut of a training knowledge base under `Knowledge_base/`, covering
  (but not limited to) training load/periodization, sleep, female physiology, race tactics,
  injury rehabilitation, recovery modalities, and nutrition.
- 2026-11-25 (v1.18): fixed inflated "consecutive logging streak". `subjective` gains a `source`
  column (user/backfill/derived) with existing rows backfilled by whether the creation date equals
  the record date. The counter used to treat after-the-fact backfilling as consecutive logging and
  reported 28 days when 16 of them were written days later; `subjective_streak_days` now counts only
  same-day real entries, `subjective_streak_days_any` reports data coverage (backfills included),
  with `subjective_days_recorded / _backfilled` breakdown, and `escalation_level` uses the strict
  count. Also fixed a latent bug where a freshly created database permanently lacked columns:
  `store_ext.ensure` cached "already done" before creating tables, so post-init_db migrations were
  skipped.
- 2026-11-21 (v1.17): fixed misleading sync status. `get_sync_status` now returns live `elapsed_s`
  and `progress.stage` (connect/collect/parse/split) for running jobs, plus `sync_verdict` and a
  historical duration baseline; jobs with identical parameters are reused and concurrent ones are
  marked `queued`. Also fixed `database is locked` during sync: the status endpoint no longer calls
  the write-heavy `build_daily_brief`, table migrations run once per process and tolerate lock
  contention, split backfills commit in batches, and audit write failures no longer break the main
  flow. Previously both "check status" and "fetch brief" errored during sync, which looked like a
  hang.
- 2026-11-12 (v1.16): `SCHEMA_VERSION` bumped to **1.8**. The previous version changed the DDL
  (primary keys of four tables gained `source`) without bumping the number, so `verify` /
  `check_version` reported a stale value and misled debugging; migrations now stamp the version on
  completion, and only copy columns present in both tables so upgrades from older versions no
  longer crash on missing columns. Removed the early probe script `scripts/coros_import.py`
  (superseded by `coros_mcp/`).
- 2026-11-12 (v1.15): added `coros-coach`, an independent COROS MCP alongside `garmin-coach`.
  Data goes into the same database and analysis uses the same `core/`, isolated by a new `source`
  dimension: `activities` gains `source`/`external_id` with `(source, external_id)` as the unique
  key, and `daily_metrics`/`engine_daily`/`sleep_stages`/`garmin_metrics` gain `source` in their
  primary keys. Old databases are rebuilt in a single transaction after a read-only probe in
  `get_conn` (idempotent). All baseline windows, load series, sleep scoring, grade pooling, and RPE
  targeting filter by source; `[source] active` selects the current source explicitly rather than
  inferring it (wearing both devices would flip the basis daily). `sleep_series` does not gain
  `source`: it is a minute-level series read straight from the SDK and COROS only provides stage
  percentages, so there is a single producer. Same version also fixed concurrent
  `database is locked` caused by `get_conn` grabbing the write lock on every connection.
- 2026-11-11 (v1.14): fixed zombie sync jobs. When a process exits mid-sync, `running` rows in
  `sync_jobs` never finished and the status panel showed a stuck sync. Jobs are now reclaimed on
  startup and before `get_sync_status` reads: a `running` job absent from memory and started more
  than 30 minutes ago is marked `interrupted`. Sync runs serially.
- 2026-11-05 (v1.13): `log_activity_rpe` gains `activity_id` (target a specific session when there
  are several in a day; ambiguity returns `E_AMBIGUOUS` with candidates, and an existing RPE returns
  `E_ALREADY_SET` requiring `overwrite=true`), and the response carries the matched activity;
  `log_subjective.sleep_feel` accepts 1–10 and converts to 1–5; fixed `get_sync_status`
  `obs_state` serialization (previously a `sqlite3.Row`) and `logging` basis (pins the day and
  echoes `as_of`); sync job history is persisted to `sync_jobs` and survives restarts.
- 2026-11-05 (v1.12): added `core/grade.py` grade-pace analysis (Minetti GAP, segment terrain
  classification, pooled uphill penalty / downhill benefit across activities); new MCP tool
  `get_grade_analysis`; split coverage filled to 568/569 activities; merged 39 duplicate
  CSV/plugin activity pairs (records deleted after migrating load fields).
- 2026-11-05 (v1.11): fixed long-missing activity splits - `start_time` was truncated to a date so
  FIT could not align with activities; added the `activity_split_detail` table (per-km and device
  laps side by side) and `get_activity_detail`; `sync_garmin` became an async job so long syncs no
  longer block the conversation.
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
