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

Run `train` regularly (e.g. daily) so the models include the latest data.

## Data

| Source | Use |
|---|---|
| [Kyiv Digital](https://kyiv.digital/storage/air-alert/stats.html) | Kyiv alerts, ground truth (2022 → now) |
| [Volunteer dataset](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset) | Alert starts in 6 neighbor oblasts |

The volunteer dataset usually lags **12–16 hours**. When it lags more than 1 hour behind `T`, the forecast switches to a model that uses Kyiv data only, and prints a warning.

## How it works

- **Two tasks.** If no alert is active at `T`, an *onset* model predicts whether a new one starts within the hour. If an alert is active, the window is trivially covered, and a *continuation* model predicts whether it will still be active at `T+1h`.
- **Models.** LightGBM with regime-aware calibration against the trailing 14-day alert rate. Baselines: climatology, persistence, rolling 14-day rate, logistic regression.
- **No leakage.** Chronological splits only, no shuffling. Every feature uses data `≤ T`. Tests check that changing the future never changes past features.
- **Time.** Raw data is in UTC; hour-of-day and weekday features use Kyiv local time (DST-safe).

## Results

Walk-forward backtest, 12 windows × 28 days (2025-12-28 → 2026-11-29). Models are retrained from scratch for every window. Skill is measured against the rolling 14-day rate (BSS > 0 means better).

| Task | Best model | Brier skill vs rolling 14d | Windows won | ROC-AUC |
|---|---|---|---|---|
| New alert in next hour | Logistic / LightGBM | **+1%** | 9–10 / 12 | ~0.60 |
| Alert still active in 1 hour | LightGBM | **+29%** | 12 / 12 | ~0.78 |

**In short:** predicting *new* alerts from siren history alone is barely better than the recent base rate. Predicting *how long an alert lasts* works well. Full numbers are in `reports/backtest.json`; fixed-window metrics and figures are in `reports/`.

## Tests

```bash
pytest -q     # 55 tests, offline, no data needed
```

## Limitations

- Uses only siren logs: no radar, aircraft or launch information.
- War phases change; retrain often.
- Neighbor data delay weakens live continuation forecasts (≈ +10% instead of +29%).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `KYIV_FORECAST_TZ` | `Europe/Kyiv` | Default timezone |
| `KYIV_FORECAST_NEIGHBOR_MAX_LAG_H` | `1.0` | Max neighbor-data delay before the Kyiv-only fallback |
| `KYIV_FORECAST_KEEP_SNAPSHOTS` | `24` | Kyiv Digital snapshots to keep (`0` = all) |

## License

MIT
