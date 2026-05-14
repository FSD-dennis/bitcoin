# Bitcoin Daily Direction Prediction (2016-2025)

This project is a modular Python 3.12 pipeline for predicting next-day Bitcoin direction with a Random Forest model and comparing it against a naive buy-and-hold baseline. It uses a strict chronological split, cache-first data loading, reproducible seeds, missing-value handling, saved outputs, and plots.

## Setup

1. Create a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Start With The Small Example

Run the synthetic sample first. It is fast, avoids network calls, and verifies the package structure end to end:

```bash
python -m bitcoin_direction.main --use-sample
```

## Full Run With Yahoo Finance Data

The pipeline uses cached data first from `data/cache/btc_usd_2016_2025.csv`. If the cache is missing, it downloads `BTC-USD` daily candles from Yahoo Finance for 2016-01-01 through 2025-12-31.

```bash
python -m bitcoin_direction.main
```

Use `--refresh-cache` to force a new download:

```bash
python -m bitcoin_direction.main --refresh-cache
```

## Outputs

Successful runs save outputs under `outputs/`:

- `outputs/models/random_forest_<run>.joblib`
- `outputs/reports/metrics_<run>.json`
- `outputs/reports/predictions_<run>.csv`
- `outputs/reports/feature_importance_<run>.csv`
- `outputs/plots/cumulative_returns_<run>.png`
- `outputs/plots/feature_importance_<run>.png`

## Project Layout

```text
.
|-- README.md
|-- requirements.txt
`-- bitcoin_direction
    |-- __init__.py
    |-- config.py
    |-- main.py
    |-- data
    |   |-- __init__.py
    |   |-- loader.py
    |   `-- sample_data.py
    |-- features
    |   |-- __init__.py
    |   `-- engineering.py
    |-- models
    |   |-- __init__.py
    |   |-- baseline.py
    |   `-- pipeline.py
    `-- reporting
        |-- __init__.py
        `-- outputs.py
```

## Modeling Notes

- Target: next-day direction, where `1` means the next close is above the current close.
- Features: 7-day return, 30-day return, 30-day rolling volatility, and 14-day RSI.
- Split: training through `2022-12-31`, testing from `2023-01-01` through `2025-12-31`.
- Leakage prevention: features only use information available at each day `t`, while the target is based on day `t+1`.
- Missing values: price fields are forward-filled after download cleanup; rolling-feature warmup rows are removed; residual feature gaps are median-imputed inside the training pipeline.
