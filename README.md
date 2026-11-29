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
   - Every fetch archives an immutable raw HTML snapshot with UTC timestamp (`data/snapshots/stats_YYYYMMDDTHHMMSSZ.html`) for full provenance and auditability.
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

## 📊 Final Evaluation Results (Test Window: Last 28 Days)

Evaluated strictly on the held-out test split (**2026-09-14 14:00 to 2026-10-12 14:00 UTC**, 672 hours).

### Table 1: Overall Test Metrics `[T, T+1h)` (All 672 Hours)
| Model | Brier Score $\downarrow$ | BSS vs Climatology $\uparrow$ | BSS vs Rolling 14d $\uparrow$ | ROC-AUC $\uparrow$ | PR-AUC $\uparrow$ | Log Loss $\downarrow$ |
|---|---|---|---|---|---|---|
| **Climatology Baseline** | 0.47920 | 0.0000 (ref) | -1.9534 | 0.4828 | 0.5949 | 1.3658 |
| **Rolling Climatology (14d)** | 0.16225 | +0.6614 (+66.1%) | 0.0000 (ref) | 0.7934 | 0.8889 | 0.4522 |
| **Persistence Baseline** | 0.23390 | +0.5119 (+51.2%) | -0.4416 | 0.7859 | 0.8337 | 0.7707 |
| **Logistic Regression (Pure-Onset + Regime)** | 0.15458 | +0.6774 (+67.7%) | +0.0473 (+4.7%) | 0.8374 | 0.9123 | 0.4365 |
| **Calibrated LightGBM (Pure-Onset + Regime)** | **0.15258** | **+0.6816 (+68.2%)** | **+0.0596 (+6.0%)** | **0.8462** | **0.9174** | **0.4342** |

---

### Table 2: Subset A — Predicting NEW Alert Onsets (`kyiv_is_active_at_T == 0`, $N = 437$ hours)
When no alert is currently sounding in Kyiv at forecast moment $T$ (the pure non-tautological ML task):

| Model | Brier Score $\downarrow$ | BSS vs Climatology $\uparrow$ | BSS vs Rolling 14d $\uparrow$ | ROC-AUC $\uparrow$ | PR-AUC $\uparrow$ | Log Loss $\downarrow$ | Base Rate |
|---|---|---|---|---|---|---|---|
| **Climatology Baseline** | 0.32099 | 0.0000 | -0.2865 | 0.4801 | 0.3880 | 0.9443 | 40.3% |
| **Rolling Climatology (14d)** | 0.24950 | +0.2227 (+22.3%) | 0.0000 | 0.5174 | 0.4037 | 0.6953 | 40.3% |
| **Persistence Baseline** | 0.35968 | -0.1205 (-12.1%) | -0.4416 | 0.5000 | 0.4027 | 1.1851 | 40.3% |
| **Logistic Regression (Pure-Onset + Regime)** | 0.23771 | +0.2595 (+26.0%) | +0.0473 (+4.7%) | 0.6202 | 0.5121 | 0.6712 | 40.3% |
| **Calibrated LightGBM (Pure-Onset + Regime)** | **0.23464** | **+0.2690 (+26.9%)** | **+0.0596 (+6.0%)** | **0.6409** | **0.5402** | **0.6677** | 40.3% |

> **Key Finding**: By separating `kyiv_is_active_at_T == 1` out of ML training/calibration, applying stateless regime-aware log-odds calibration (`RegimeAwareCalibrator`), and refitting on `Train + Val`, **LightGBM beats every baseline — including causal 14-day Rolling Climatology (+6.0% BSS) and Logistic Regression — across all discrimination and calibration metrics**.

---

### Table 3: Subset B — Alert Continuation at $T+1\text{h}$ (`kyiv_is_active_at_T == 1`, $N = 235$ hours)
Because any active alert at $T$ deterministically intersects $[T, T+1\text{h})$, Subset B evaluates the genuinely non-trivial operational task: **$Y^{\text{cont}}_T = \mathbb{I}[\text{alert still active at } T + 1\text{h}]$** (empirical rate `53.2%`):

| Model | Brier Score $\downarrow$ | BSS vs Cont. Clim $\uparrow$ | ROC-AUC $\uparrow$ | PR-AUC $\uparrow$ | Log Loss $\downarrow$ | Empirical Rate |
|---|---|---|---|---|---|---|
| **Continuation Climatology** | 0.25339 | 0.0000 | 0.5000 | 0.5319 | 0.6999 | 53.2% |
| **Continuation Rolling (14d)** | 0.26141 | -0.0316 | 0.4297 | 0.4775 | 0.7164 | 53.2% |
| **Continuation Logistic** | 0.25600 | -0.0103 | 0.6367 | 0.6668 | 0.7090 | 53.2% |
| **Continuation LightGBM** | **0.23565** | **+0.0700 (+7.0%)** | **0.6524** | **0.6768** | **0.6632** | 53.2% |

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
============================== 42 passed in 3.97s ==============================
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
```

You can also pass `--latest` to evaluate on the newest 28 days available in the snapshot, or run `python src/train_and_evaluate.py` directly.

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

## ⚠️ Limitations & Future Work

1. **Non-Stationarity & Regime Shifts**:
   - The intensity and tactics of aerial attacks (e.g. drone attack waves vs missile strikes) fluctuate across different war phases. Models trained on earlier years need periodic rolling retraining or recency weighting.
2. **Volunteer Regional Data Lag**:
   - While Kyiv Digital updates within seconds, volunteer regional datasets can occasionally suffer scraping latency or unannounced upstream channel formatting changes.
3. **Unobserved Tactical Variables**:
   - The model observes only civilian siren logs. It does not observe strategic bomber takeoffs (Tu-95MS/Olenya), radar contacts, or sea-based cruise missile carrier sorties, which could provide additional early warning signals.
4. **Multiple Forecast Horizons**:
   - Currently focused on the immediate $[T, T+1\text{h})$ window. Future iterations could train multi-output models for horizons $T+3\text{h}$, $T+6\text{h}$, and $T+12\text{h}$.

---

## 📜 License
MIT License. Open-source research project.
