# Demand Forecasting with MLOps

![tests](https://github.com/Shivamprajapatigit/demand-forecasting/actions/workflows/tests.yml/badge.svg)

Forecasts daily unit sales for 50 items across 10 stores, 28 days ahead.
Covers leakage-safe features, rolling-origin backtesting, MLflow tracking,
a FastAPI service in Docker, and a simple forecast monitor.

**Live demo:** https://demand-forecasting.onrender.com/docs
(Hosted on Render's free tier. It sleeps after 15 minutes without traffic, so the first request can take about a minute.)

## Data
Kaggle "Store Item Demand Forecasting Challenge" `train.csv`:
913,000 rows, 10 stores x 50 items, 2013-01-01 to 2017-12-31.
The data is clean (no missing values or duplicates), so cleaning was not part of this project.
Put it at `data/raw/train.csv` (not included in the repo).

## Results
Rolling-origin backtest: 5 windows of 28 days. For each window, training uses only data before it.
Metric is WAPE (sum of absolute error / sum of actual sales). Lower is better.

| Model | WAPE | MAE |
|---|---|---|
| Best baseline (same weekday, average of last 4 weeks) | 0.177 | 9.63 |
| LightGBM (Poisson objective) | 0.106 | 6.07 |

WAPE by window, last 28 days first:

| Window | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Baseline | 0.357 | 0.139 | 0.121 | 0.128 | 0.141 |
| LightGBM | 0.122 | 0.104 | 0.104 | 0.102 | 0.099 |

LightGBM is about 40% better than the baseline on average and about 23% better if window 0 is excluded.
Window 0 is December, where the Nov-to-Dec level drop (about 29%) hurts the baseline most.

Plots are in `reports/`: `eda.png`, `forecast_vs_actual.png`, `shap_importance.png`.

## How it works
- **Features** (`src/features.py`): lags, rolling means and last-year level. Every feature is at least 28 days old,
  so nothing from the forecast period leaks into the features.
- **Backtest** (`src/lgbm.py`): 5 rolling windows, never trains on the future.
- **Tuning** (`src/tune.py`): nested validation over 3 configs, logged to MLflow.
  Tuning gave no gain (0.1062 vs 0.106), so the default config was kept.
- **Error analysis** (`src/analyze.py`): bias is small (about +0.4%). Mondays and stores 5, 6, 7 are weakest.
  SHAP top features: `roll7`, `month`, `lag_28`.
- **Serving** (`src/api.py`): FastAPI, `GET /forecast?store=1&item=1` returns 28 daily forecasts.
  `train_final.py` checks that serving features match offline features (max difference 0.000000).
- **Tests**: `python -m pytest -q tests` (4 tests: health, 28 valid days, unknown series 404, bad input 422).
- **Monitor** (`src/monitor.py`): compares actual vs forecast on the latest 28 days and alerts on
  WAPE > 1.3x backtest, bias beyond +/-10%, or a single store with very high error.

## Run it
```bash
pip install -r requirements.txt        # full environment, see note below
python src/explore.py
python src/baselines.py
python src/lgbm.py
python src/analyze.py
python src/tune.py                     # MLflow: mlflow ui --backend-store-uri sqlite:///mlflow.db
python src/train_final.py              # writes artifacts/
python -m pytest -q tests
uvicorn api:app --app-dir src --port 8000
python src/monitor.py
```

Docker:
```bash
docker build -t demand-forecast .
docker run --rm -p 8000:8000 demand-forecast
curl "http://localhost:8000/forecast?store=1&item=1"
```

## Limitations
- The dataset is a clean Kaggle competition set. Real retail data has promotions, holidays, stock-outs and returns, which are not modelled here.
- The error looks close to Poisson noise (WAPE x sqrt(mean sales) is about 0.8 for all items), so large further gains are unlikely from tuning alone. This is a sign, not proof.
- Only 5 backtest windows, all from the last 5 months of the data.
- The monitor was tested with **simulated** shocks (sales scaled down), not real drift. Its thresholds were chosen by hand, not tuned.
- No input-distribution drift check yet.
- Deployed on a free Render instance for demo only: no autoscaling, no authentication, and it sleeps when idle.
