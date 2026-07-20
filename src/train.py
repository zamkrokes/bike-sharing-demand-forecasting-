"""Train baselines and LightGBM on a chronological split; print a metrics table."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from features import CATEGORICAL, build_features, feature_columns, load_raw

TEST_HOURS = 24 * 7 * 10  # final 10 weeks held out
VAL_HOURS = 24 * 7 * 4    # 4 weeks before that for early stopping


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > 0
    return float(np.mean(np.abs(y_true - y_pred)[mask] / denom[mask]) * 100)


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "sMAPE_%": smape(np.asarray(y_true), np.asarray(y_pred)),
    }


def main() -> None:
    df = build_features(load_raw())
    features = feature_columns(df)

    test = df.iloc[-TEST_HOURS:]
    val = df.iloc[-(TEST_HOURS + VAL_HOURS):-TEST_HOURS]
    train = df.iloc[:-(TEST_HOURS + VAL_HOURS)]
    print(f"train={len(train)}  val={len(val)}  test={len(test)} rows")

    results = []

    # Baselines: last hour, and same hour one week earlier.
    results.append(evaluate("naive (t-1)", test["cnt"], test["lag_1"]))
    results.append(evaluate("seasonal naive (t-168)", test["cnt"], test["lag_168"]))

    # Ridge regression on the same features (one-hot for categoricals).
    ridge = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough")),
        ("model", Ridge(alpha=1.0)),
    ])
    ridge.fit(pd.concat([train, val])[features], pd.concat([train, val])["cnt"])
    results.append(evaluate("ridge", test["cnt"], ridge.predict(test[features])))

    # LightGBM with early stopping on the chronological validation set.
    lgbm = LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    lgbm.fit(
        train[features], train["cnt"],
        eval_set=[(val[features], val["cnt"])],
        eval_metric="mae",
        callbacks=[early_stopping(100), log_evaluation(0)],
    )
    results.append(evaluate("lightgbm", test["cnt"], lgbm.predict(test[features])))

    table = pd.DataFrame(results).set_index("model").round(2)
    print("\n=== Held-out test metrics (last 10 weeks) ===")
    print(table.to_string())

    importance = (
        pd.Series(lgbm.feature_importances_, index=features)
        .sort_values(ascending=False)
        .head(10)
    )
    print("\nTop 10 LightGBM feature importances:")
    print(importance.to_string())


if __name__ == "__main__":
    main()
