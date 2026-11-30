# Kyiv Air Alert Forecast 🚨

A leakage-safe machine learning system that forecasts the probability of an air raid alert in **Kyiv City** in the forward 1-hour window $[T, T+1\text{h})$ strictly using information published and available prior to moment $T$.

Evaluated out-of-sample on the freshest 28-day period (**2026-09-14 14:00 to 2026-10-12 14:00 UTC**, 672 hours) with strictly chronological splits.

---

## 📌 Problem Formulation

Given an arbitrary forecast moment $T$:
* **Target ($Y_T \in \{0, 1\}$)**: Whether any air alert in Kyiv city intersects the one-hour window $[T, T+1\text{h})$.
* **Information Constraint**: All features $\mathbf{X}_T$ must be computed strictly from events and status updates published at or before $T$ ($\mathcal{D}_{\le T}$).
* **Primary Objective**: Provide well-calibrated, reliable alert probabilities $P(Y_T = 1 \mid \mathcal{D}_{\le T})$ rather than uncalibrated scores, minimizing Brier Score and Log Loss while maximizing Brier Skill Score against historical baselines.

---

## 🏛️ Architecture & Data Sources

```mermaid
flowchart TD
    A["Kyiv Digital (Official Ground Truth)\nhttps://kyiv.digital/storage/air-alert/stats.html"] --> B["Immutable Snapshot Archiving\ndata/snapshots/stats_YYYYMMDDTHHMMSSZ.html"]
    B --> C["Interval Parser (UTC)\nExact Start & All-Clear Timestamps"]
    
    D["Volunteer Dataset (eTryvoga)\nNeighbor Oblasts: Kyiv Obl, Chernihiv, Sumy, Poltava..."] --> E["Filter started_at <= T\nMask finished_at when naive=True"]
    
    C --> F["Uniform Hourly Grid (UTC)\nT = 00:00, 01:00, ..."]
    E --> G["Strict Causal Feature Extraction (<= T, 28 features)\n- Kyiv alert status, duration & lags [T-1h..T-24h, 48h decay]\n- Causal 14d onset regime rate (kyiv_onset_rate_14d)\n- Neighbor starts, East corridor decay, distinct active regions\n- Europe/Kyiv Calendar: cyclical hour (sin/cos), day_of_week"]
    F --> G
    
    G --> H["Chronological Partition (NO SHUFFLE)\nTrain: 2022-03-01 -> 2026-08-17\nVal: 2026-08-17 -> 2026-09-14 (28d)\nTest: 2026-09-14 -> 2026-10-12 (28d)"]
    
    H --> I["Separated Task Architecture & Regime Calibration\n- Climatology / Rolling 14d Climatology / Persistence\n- Pure-Onset LogisticRegression & LightGBM (is_active == 0) + RegimeAwareCalibrator\n- AlertContinuationModel (is_active == 1 -> active at T+1h)"]
    
    I --> J["Out-of-Sample Test Evaluation & Figures\nreports/metrics_test.json\nreports/figures/*.png"]
    I --> K["CLI & Service Interface\n./kyiv-forecast / src/service.py"]
```

### Data Sources
1. **Kyiv Digital («Київ Цифровий»)** — **Primary Ground Truth**:
   - Official municipal emergency notification service for Kyiv City.
   - Parsed from public records (`https://kyiv.digital/storage/air-alert/stats.html`), providing complete alert start and all-clear timestamps from 25 February 2022 to the current day.
   - Every fetch archives an immutable raw HTML snapshot with UTC timestamp (`data/snapshots/stats_YYYYMMDDTHHMMSSZ.html`) for provenance; the newest 24 are kept by default (`KYIV_FORECAST_KEEP_SNAPSHOTS=0` keeps the full archive).
2. **Volunteer Siren Dataset (`eTryvoga`)** — **Auxiliary Spatial Proxy**:
   - Used exclusively to capture spatial alert propagation from adjacent regions: **Kyiv Oblast, Chernihiv, Sumy, Poltava, Cherkasy, and Zhytomyr**.
   - **Handling of `naive=True`**: Approximately 5% of volunteer rows have missing all-clears filled with an artificial `+30 min` duration. All ML features use **strictly `started_at`** (elapsed hours, regional starts, East corridor decay, distinct wave breadth), while live CLI active-neighbor indicators mask `finished_at` to `NaT` whenever `naive=True`.

---

## 🛡️ Strict Data Leakage Defense

Time-series forecasting in defense applications is notoriously prone to subtle lookahead bias. This project enforces multi-layered leakage prevention:

1. **Chronological Splitting (Zero Shuffle, Zero Gaps, Zero Overlaps)**:
   - **Train**: `[2022-03-01 00:00:00 UTC, 2026-08-17 14:00:00 UTC)` — 39,134 hours (1,630.6 days)
   - **Validation**: `[2026-08-17 14:00:00 UTC, 2026-09-14 14:00:00 UTC)` — 672 hours (exactly 28.0 days)
   - **Test**: `[2026-09-14 14:00:00 UTC, 2026-10-12 14:00:00 UTC)` — 672 hours (exactly 28.0 days)
   - Total continuous partition: **40,478 consecutive hours**.
2. **Ongoing Alert Masking**:
   - For any alert that began before $T$ and remains active at $T$, its eventual completion timestamp in the future is strictly masked. Features observe only the elapsed duration up to $T$.
3. **No `month` Feature**:
   - Annual calendar month features were deliberately excluded because 4 Octobers over 4 years reflect fundamentally different strategic phases of the war rather than stationary seasonality.
4. **Timezone Harmonization**:
   - Raw event timestamps are parsed and unified into UTC.
   - Diurnal calendar features (`hour_of_day`, `day_of_week`) are computed in local time (`Europe/Kyiv`), with verified support for Daylight Saving Time (DST) transitions.
5. **Automated Leakage Verification Tests (`tests/test_leakage.py`)**:
   - Tests perturb, modify, or add fake future alerts strictly after a cutoff $T_{\text{cut}}$, asserting 100% exact numerical identity for all feature vectors $\le T_{\text{cut}}$.

---

## 📊 Evaluation Results

> **How to read these numbers.** When an alert is already sounding at $T$, every model outputs ≈1.0 and is trivially right, so "overall" metrics over all hours look impressive (ROC-AUC ≈ 0.85) while saying little. The genuine forecasting tasks are **Subset A** (will a *new* alert start in $[T, T+1\text{h})$?) and **Subset B** (will the current alert still be active at $T+1\text{h}$?). The honest reference for both is the causal **Rolling 14d** base rate.

### Walk-forward backtest (primary result)

`./kyiv-forecast backtest -n 12` refits every model from scratch for 12 consecutive 28-day test windows (**2025-12-28 → 2026-11-29**, ~11 months), validating on the preceding 28 days and training on everything before. BSS is relative to Rolling 14d (`reports/backtest.json`).

**Subset A — new alert onset** (`kyiv_is_active_at_T == 0`):

| Model | Mean Brier ↓ | Mean BSS vs Rolling 14d ↑ | Std BSS | Windows beating Rolling 14d | Mean ROC-AUC ↑ |
|---|---|---|---|---|---|
| Climatology (hour-of-day) | 0.12144 | −0.0956 | 0.069 | 0 / 12 | 0.528 |
| Persistence | 0.12738 | −0.0893 | 0.136 | 5 / 12 | 0.500 |
| **Rolling Climatology (14d)** | 0.10850 | 0.0000 (ref) | — | — | 0.499 |
| Logistic Regression (Pure-Onset + Regime) | **0.10628** | **+0.0130** | 0.020 | 9 / 12 | 0.595 |
| Calibrated LightGBM (Pure-Onset + Regime) | 0.10816 | +0.0058 | 0.024 | 9 / 12 | **0.601** |
| Calibrated LightGBM, Kyiv-only features | 0.10690 | +0.0132 | 0.035 | 10 / 12 | 0.601 |

**Subset B — alert continuation at $T+1\text{h}$** (`kyiv_is_active_at_T == 1`):

| Model | Mean Brier ↓ | Mean BSS vs Rolling 14d ↑ | Std BSS | Windows beating Rolling 14d | Mean ROC-AUC ↑ |
|---|---|---|---|---|---|
| Continuation Climatology | 0.24536 | +0.0032 | 0.094 | 7 / 12 | 0.500 |
| Continuation Rolling (14d) | 0.24853 | 0.0000 (ref) | — | — | 0.446 |
| Continuation Logistic | 0.17970 | +0.2753 | 0.188 | 11 / 12 | **0.794** |
| **Continuation LightGBM** | **0.17540** | **+0.2925** | 0.229 | **12 / 12** | 0.783 |
| Continuation LightGBM, Kyiv-only features | 0.22284 | +0.1008 | 0.116 | 9 / 12 | 0.666 |

> **Key findings.**
> 1. **Onset is barely predictable from siren logs alone.** All ML models sit within ~1% BSS of the causal 14-day base rate (ROC-AUC ≈ 0.60). A single favourable 28-day window can show +6% (as an earlier version of this README did); across 12 windows the edge is small and noisy.
> 2. **Continuation is where the models earn their keep:** LightGBM improves Brier by ~29% over Rolling 14d and wins in every window.
> 3. **Neighbor-oblast features matter for continuation, not for onset.** Removing them costs ~19 BSS points on Subset B but nothing on Subset A, which is why the live service can safely fall back to Kyiv-only onset models when the volunteer dataset lags.

### Fixed benchmark window (2026-09-14 14:00 → 2026-10-12 14:00 UTC, 672 hours)

Produced by `./kyiv-forecast train` (`reports/metrics_test.json`, figures below). Shown for continuity; prefer the backtest above.

| Model | Overall Brier ↓ | Onset Brier ↓ | Onset BSS vs Rolling 14d ↑ | Onset ROC-AUC ↑ | Continuation Brier ↓ | Continuation BSS vs Rolling 14d ↑ |
|---|---|---|---|---|---|---|
| Climatology | 0.47920 | 0.32099 | −0.2865 | 0.480 | 0.25339 | +0.0307 |
| Rolling Climatology (14d) | 0.16225 | 0.24950 | 0.0000 | 0.517 | 0.26141 | 0.0000 |
| Persistence | 0.23390 | 0.35968 | −0.4416 | 0.500 | — | — |
| Logistic Regression | **0.15486** | **0.23814** | **+0.0455** | 0.619 | 0.25600 | +0.0207 |
| Calibrated LightGBM | 0.15933 | 0.24501 | +0.0180 | **0.640** | **0.23244** | **+0.1108** |
| Calibrated LightGBM, Kyiv-only | 0.15666 | 0.24091 | +0.0345 | 0.638 | 0.24449 | +0.0647 |

Calibration is fitted on expanding-window **out-of-time** predictions (3 × 28-day blocks) after the final Train + Val refit, so the calibrator always matches the served model and never sees its in-sample scores.

---

## 📈 Diagnostic Visualizations

### 1. ROC and Precision-Recall Curves (Subset A: New Alert Onset)
Comparative discrimination on non-active hours (`kyiv_is_active_at_T == 0`) on the held-out test split.
![ROC and PR Curves](reports/figures/roc_pr_curves.png)

### 2. Probability Calibration (Overall & Subset A Reliability Diagrams)
Stateless `RegimeAwareCalibrator` adapts raw onset probabilities to causal 14-day base rates without bimodal `is_active == 1` distortion.
![Calibration Curve](reports/figures/calibration_curve.png)

### 3. Feature Importance (Pure-Onset LightGBM Gain)
Leading predictive signals include recent Kyiv activity decays, regional corridor timing (`kyiv_oblast_hours_since_last_start`, `east_corridor_decay_12h`), and diurnal cycle encodings.
![Feature Importance](reports/figures/feature_importance.png)

### 4. Forecast Timeline vs Ground Truth (Last 7 Days)
Overlay of actual Kyiv alerts (red shading) against regime-calibrated LightGBM predicted probability (green curve) and 14-day rolling climatology baseline (brown dashed line).
![Timeline Actual vs Forecast](reports/figures/timeline_actual_vs_pred.png)

---

## 🚀 Getting Started

### 1. Installation

Python 3.10+ is supported (tested on Python 3.14).

```bash
# Clone the repository
git clone https://github.com/ganfay/kyiv-alert-forecast-ai-agentic-stage-2.git
cd kyiv-alert-forecast-ai-agentic-stage-2

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (or editable install: pip install -e .[dev])
pip install -r requirements.txt
```

### 2. Run Tests (Offline, Zero Data Required)

All tests run cleanly on a fresh clone with zero pre-downloaded data files:

```bash
pytest -v
```

Expected output:
```text
============================== 55 passed in ~8s ==============================
```

### 3. Sync Data & Train Models

Raw datasets (`data/`) and trained weights (`reports/models/`) are excluded from Git and synced on demand (or auto-bootstrapped on your first `./kyiv-forecast` run):

```bash
# Zero-config first run (downloads fresh data, trains models, prints forecast)
./kyiv-forecast

# Or explicitly download data, reset local cache, and train with full reports
./kyiv-forecast reset
./kyiv-forecast sync
./kyiv-forecast train

# Walk-forward backtest over 12 consecutive 28-day windows (~1-2 min)
./kyiv-forecast backtest -n 12
```

`train` first evaluates on the Test split (fixed benchmark window, or the newest 28 days with `--latest`), writes `reports/metrics_test.json` and figures, and then **refits the served models on all available data** (Val = the most recent 28 days, followed by a Train + Val refit). Live forecasts therefore never lag the data by the length of the evaluation split; pass `--no-production-refit` to serve the evaluation models instead. Re-run `train` periodically (e.g. daily) to keep the served models current.

### 4. CLI Usage (`./kyiv-forecast`)

The `./kyiv-forecast` wrapper automatically uses `.venv` (even without activating it):

```bash
# Forecast right now (auto-refreshes stale caches)
./kyiv-forecast

# Specific Kyiv local time, time-only today, custom timezone, or relative offset
./kyiv-forecast -t "2026-10-12 18:00:00"
./kyiv-forecast -t "18:30"
./kyiv-forecast --tz Europe/Warsaw -t "17:00"
./kyiv-forecast --tz system
./kyiv-forecast -t "-2h" --offline

# Operational inspection & cache management commands
./kyiv-forecast status
./kyiv-forecast history -n 10
./kyiv-forecast sync -f
./kyiv-forecast reset
```

Output example (`./kyiv-forecast -t "2026-10-12 18:00:00"`):
```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚨 KYIV AIR ALERT FORECAST  [T, T+1h)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Вікно (Київ):   2026-10-12  18:00 -> 19:00 EEST
  Момент T (UTC): 2026-10-12 15:00:00 UTC
  Свіжість даних: знімок Київ Цифровий (щойно)
  Стан у Києві:   🟢 ТИХО (відбій 15 хв тому · попередня тривала 7 хв)
──────────────────────────────────────────────────────────────────────────
  Прогноз [T, T+1h):  [███████░░░░░░░░░░░░░]  35.3%  [ПОМІРНИЙ РИЗИК]
    ├─ Калібрована (LightGBM + Regime):  35.3%
    ├─ Сира оцінка (Raw LightGBM):       16.6%
    ├─ Кліматологія 14д (Rolling):       38.8%
    ├─ Інерція (Persistence):             5.8%
    └─ Історична база (Climatology):      8.2%
──────────────────────────────────────────────────────────────────────────
  🛰️  Сусідні області (Київська, Чернігівська, Сумська, Полтавська, Черкаська, Житомирська):
     🔴 Активні зараз (підтверджені): Житомирська область (з 17:49, 10 хв), Полтавська область (з 17:44, 16 хв)
     Стартів за [T-1h, T): 4 (Київська обл.: 2)  |  за [T-3h, T): 8  |  за [T-6h, T): 13
       • Київська область — 7 хв тому (17:53)
       • Житомирська область — 10 хв тому (17:49)
       • Полтавська область — 16 хв тому (17:44)
       • Київська область — 21 хв тому (17:38)
       • Київська область — 1 год 37 хв тому (16:23)
       • Київська область — 1 год 39 хв тому (16:20)
       ... ще 2 подій за останні 3 год
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

JSON output for bots / APIs (also compatible with `python src/predict.py --json`):
```bash
./kyiv-forecast -t "2026-10-12 18:00:00" --json
```

---

### Live data freshness & Kyiv-only fallback

The volunteer neighbor dataset is published with a delay (typically ~12–16 h behind Kyiv Digital). The service measures that delay from the dataset's latest event across **all** regions and, when it exceeds `KYIV_FORECAST_NEIGHBOR_MAX_LAG_H` (default 1 h), switches to the Kyiv-only twins of the onset and continuation models, so stale "no neighbor activity" never masquerades as a quiet sky. The CLI shows the delay in the freshness line, and JSON exposes `model_variant` and `data_freshness.neighbor_data_lag_hours`.

| Environment variable | Default | Meaning |
|---|---|---|
| `KYIV_FORECAST_TZ` | `Europe/Kyiv` | Default display/input timezone |
| `KYIV_FORECAST_NEIGHBOR_MAX_LAG_H` | `1.0` | Max neighbor-data delay before falling back to Kyiv-only models |
| `KYIV_FORECAST_KEEP_SNAPSHOTS` | `24` | Number of newest Kyiv Digital snapshots kept (~1 MB each); `0` keeps all |

## ⚠️ Limitations & Future Work

1. **Non-Stationarity & Regime Shifts**:
   - The intensity and tactics of aerial attacks (e.g. drone attack waves vs missile strikes) fluctuate across different war phases. Models trained on earlier years need periodic rolling retraining or recency weighting.
2. **Volunteer Regional Data Lag**:
   - While Kyiv Digital updates within seconds, the volunteer dataset lags by hours. The Kyiv-only fallback keeps onset forecasts honest, but live continuation forecasts lose most of their neighbor-driven skill (Subset B BSS ≈ +10% instead of ≈ +29%). A real-time neighbor source would close this gap.
3. **Unobserved Tactical Variables**:
   - The model observes only civilian siren logs. It does not observe strategic bomber takeoffs (Tu-95MS/Olenya), radar contacts, or sea-based cruise missile carrier sorties, which could provide additional early warning signals.
4. **Multiple Forecast Horizons**:
   - Currently focused on the immediate $[T, T+1\text{h})$ window. Future iterations could train multi-output models for horizons $T+3\text{h}$, $T+6\text{h}$, and $T+12\text{h}$.

---

## 📜 License
MIT License. Open-source research project.
