"""Leakage-free feature engineering for the hourly bike sharing series."""

import pathlib

import numpy as np
import pandas as pd

RAW_CSV = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "hour.csv"

LAGS = [1, 24, 168]
ROLLING_WINDOWS = [24, 168]

CATEGORICAL = ["season", "weathersit", "hr", "weekday", "mnth"]
NUMERIC = ["temp", "atemp", "hum", "windspeed", "holiday", "workingday", "yr"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, parse_dates=["dteday"])
    ts = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.assign(timestamp=ts).set_index("timestamp").sort_index()
    # The raw series has missing hours (outages); reindex to a complete
    # hourly grid so lag features align to real time offsets.
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)
    df["cnt"] = df["cnt"].fillna(0)
    df[CATEGORICAL + NUMERIC] = df[CATEGORICAL + NUMERIC].ffill()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[CATEGORICAL + NUMERIC + ["cnt"]].copy()
    for lag in LAGS:
        out[f"lag_{lag}"] = out["cnt"].shift(lag)
    for window in ROLLING_WINDOWS:
        # shift(1) first: the rolling mean at time t must only see data
        # strictly before t.
        out[f"rmean_{window}"] = out["cnt"].shift(1).rolling(window).mean()
    out["hour_sin"] = np.sin(2 * np.pi * out["hr"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hr"] / 24)
    out = out.dropna()
    for col in CATEGORICAL:
        out[col] = out[col].astype("category")
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "cnt"]
