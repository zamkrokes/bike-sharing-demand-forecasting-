# Bike Sharing Demand Forecasting

Hourly demand forecasting on the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), comparing a **LightGBM** model against classical baselines (naive, seasonal naive, ridge regression) under a proper time-based evaluation.

The goal is a clean, reproducible forecasting workflow: leakage-free feature engineering, chronological train/validation split, and a like-for-like metrics comparison — the parts that actually decide whether a forecast is usable, rather than model choice alone.

## Approach

- **Features**: calendar features (hour, weekday, month, holiday, working day), weather (temperature, humidity, wind), and lagged demand (1h, 24h, 168h) plus rolling means. All lags are shifted so no future information leaks into training.
- **Baselines**: naive (last hour), seasonal naive (same hour last week), ridge regression on the same feature set.
- **Model**: LightGBM regressor with early stopping on a chronological validation split.
- **Evaluation**: MAE, RMSE and sMAPE on a held-out final segment (last 10 weeks), identical for all models.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py   # fetches the UCI dataset into data/raw/
python src/train.py           # trains all models, prints the metrics table
```

## Results

Held-out test metrics on the final 10 weeks (identical features and split for all models):

| model | MAE | RMSE | sMAPE % |
|---|---|---|---|
| naive (t-1) | 67.8 | 108.0 | 47.0 |
| seasonal naive (t-168) | 79.4 | 135.7 | 52.0 |
| ridge | 47.5 | 70.1 | 43.0 |
| **lightgbm** | **23.1** | **35.5** | **25.8** |

The strongest features are the demand lags (1h, 24h, 168h) and 24h rolling mean, followed by humidity, hour of day and wind speed.

## Project structure

```
src/
  download_data.py   # dataset download & extraction
  features.py        # leakage-free feature engineering
  train.py           # baselines + LightGBM, chronological evaluation
data/                # created locally, not committed
```

## License

MIT
