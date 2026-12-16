# Kyiv Air Alert Forecast 🚨

Predicts the probability of an air raid alert in **Kyiv City** in the next hour `[T, T+1h)`, using only data published before `T`.

## Quick start

```bash
git clone https://github.com/ganfay/kyiv-alert-forecast-ai-agentic-stage-2.git
cd kyiv-alert-forecast-ai-agentic-stage-2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./kyiv-forecast          # first run downloads data, trains models, prints a forecast
```

## Commands

```bash
./kyiv-forecast                    # forecast for now
./kyiv-forecast -t "18:30"         # today 18:30 Kyiv time
./kyiv-forecast -t "-2h"           # 2 hours ago (also: -30m, -1d, "2h ago")
./kyiv-forecast -t "2026-11-29 18:00" --json
./kyiv-forecast --tz Europe/Warsaw # input/output in another timezone

./kyiv-forecast status             # data and model state
./kyiv-forecast history -n 10      # recent alerts in Kyiv and neighbor oblasts
./kyiv-forecast sync -f            # re-download data
./kyiv-forecast train              # evaluate, then refit served models on all data
./kyiv-forecast backtest -n 12     # walk-forward backtest (12 × 28-day windows)
./kyiv-forecast reset              # delete data and models
```

Run `train` regularly (e.g. daily). It re-downloads data older than 6 hours; use `--offline` to train on the local cache.

## Data

| Source | Use |
|---|---|
| [Kyiv Digital](https://kyiv.digital/storage/air-alert/stats.html) | Kyiv alerts, ground truth (2022 → now) |
| [Volunteer dataset](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset) | Alert starts in 6 neighbor oblasts |

The volunteer dataset is published hours late, and an alert appears in it only after it ends. So the **live forecast uses Kyiv data only**; neighbor alerts are shown for information and used in backtest experiments.

## How it works

- **Two tasks.** If no alert is active at `T`, an *onset* model predicts whether a new one starts within the hour. If an alert is active, the window is trivially covered, and a *continuation* model predicts whether it will still be active at `T+1h`.
- **Models.** Two small logistic regressions on Kyiv history. The onset one is calibrated against the trailing 14-day alert rate. LightGBM and neighbor-data variants are trained only for comparison: on live-available data they were not better.
- **Baselines.** Climatology, persistence, rolling 14-day rate, and a duration table (how long the alert has lasted → chance it goes on).
- **Guards.** The forecast warns when the source looks stuck, the models are older than 7 days, or `T` was already in the training data.
- **No leakage.** Chronological splits only, no shuffling. Every feature uses data `≤ T`. Tests check that changing the future never changes past features.
- **Time.** Raw data is in UTC; hour-of-day and weekday features use Kyiv local time (DST-safe).

## Results

Walk-forward backtest, 12 windows × 28 days (2025-12-29 → 2026-11-30). Models are retrained from scratch for every window. Skill is the Brier improvement over the rolling 14-day rate, pooled over all hours, with a 95% interval (bootstrap over weeks).

| Task | Model | All 12 windows | Latest 4 windows |
|---|---|---|---|
| New alert in next hour | **Logistic, Kyiv only (live)** | **+2.2%** [+0.8, +3.8] | +3.5% [+1.2, +5.9] |
| | LightGBM, Kyiv only | +1.6% [−0.9, +4.5] | +2.1% [−2.1, +7.2] |
| Alert still active in 1 hour | **Logistic, Kyiv only (live)** | **+6.0%** [+0.8, +11.8] | +1.8% [−1.0, +5.7] |
| | Duration table (no ML) | +5.1% [+0.0, +10.7] | +1.3% [−4.4, +7.4] |
| | LightGBM + neighbors (not available live) | +15.5% [+8.5, +24.9] | +3.3% [−3.4, +10.4] |

**In short:** siren history alone gives a small, real improvement over the recent base rate, not more. For alert duration the live model is about as good as a simple table.

The live models were chosen after seeing these 12 windows, so they were also scored on 16 later days (2026-11-30 → 2026-12-16): +0.5% [−2.6, +4.0] for new alerts and +16% [+5, +30] for duration, only 63 hours. The duration table did better there (+24%). This is too little data for a final answer.

An earlier version of this README claimed **+29%** for duration. That was an average of per-window scores, where quiet months with few alerts weighed as much as busy ones, and it used neighbor data that does not exist yet at forecast time.

Full numbers: `reports/backtest.json`, `reports/unseen_days_check.json`; fixed-window metrics and figures are in `reports/`.

## Tests

```bash
pytest -q     # 73 tests, offline, no data needed
```

## Limitations

- Uses only siren logs: no radar, aircraft or launch information.
- War phases change; retrain often.
- Kyiv Digital times have minute precision, so an alert at 12:00:40 counts as active at 12:00:00. This moves 49 of 41,600 hours out of the "new alert" set.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `KYIV_FORECAST_TZ` | `Europe/Kyiv` | Default timezone |
| `KYIV_FORECAST_MODEL_MAX_AGE_DAYS` | `7` | Warn when the models are older than this |
| `KYIV_FORECAST_KEEP_SNAPSHOTS` | `24` | Kyiv Digital snapshots to keep (`0` = all) |

## License

MIT
