from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "sales_forecasting.csv"
ARTIFACT_DIR = ROOT / "artifacts"


def clean_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().str.replace("_", " ", regex=False)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates()
    for col in ["region", "store_type", "channel", "promotion_type", "season"]:
        df[col] = clean_text(df[col])
    return df.sort_values(["store_id", "date"]).reset_index(drop=True)


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df.groupby("store_id")[col].transform(lambda s: s.fillna(s.median()))
            df[col] = df[col].fillna(df[col].median())
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["month_num"] = df["date"].dt.month
    df["quarter_num"] = df["date"].dt.quarter
    df["sales_log"] = np.log1p(df["sales_amount_usd"])
    df["ad_spend_log"] = np.log1p(df["ad_spend_usd"])
    df["foot_traffic_log"] = np.log1p(df["foot_traffic"])
    df["inventory_log"] = np.log1p(df["inventory_level"])
    df["temperature_sq"] = df["temperature_c"] ** 2
    df["is_promo"] = (df["promotion_type"] != "none").astype(int)
    df["is_online"] = (df["channel"] == "online").astype(int)
    return df


def time_split(df: pd.DataFrame):
    cutoff_train = df["date"].quantile(0.70)
    cutoff_valid = df["date"].quantile(0.85)
    train = df[df["date"] <= cutoff_train].copy()
    valid = df[(df["date"] > cutoff_train) & (df["date"] <= cutoff_valid)].copy()
    test = df[df["date"] > cutoff_valid].copy()
    return train, valid, test


def build_matrix(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame):
    target = "sales_amount_usd"
    drop_cols = ["date", "sales_log", target, "store_id", "store_name", "holiday_name", "weather_event"]
    feature_cols = [c for c in train.columns if c not in drop_cols]

    combined = pd.concat([train, valid, test], axis=0)
    combined = pd.get_dummies(combined, columns=["region", "store_type", "channel", "product_category", "promotion_type", "season", "day_of_week", "city"], drop_first=True)

    train_n = len(train)
    valid_n = len(valid)
    train_X = combined.iloc[:train_n].drop(columns=drop_cols, errors="ignore").copy()
    valid_X = combined.iloc[train_n:train_n + valid_n].drop(columns=drop_cols, errors="ignore").copy()
    test_X = combined.iloc[train_n + valid_n:].drop(columns=drop_cols, errors="ignore").copy()

    y_train = train[target].to_numpy(dtype=float)
    y_valid = valid[target].to_numpy(dtype=float)
    y_test = test[target].to_numpy(dtype=float)

    num_cols = train_X.select_dtypes(include=[np.number]).columns.tolist()
    means = train_X[num_cols].mean()
    stds = train_X[num_cols].std().replace(0, 1)

    train_X[num_cols] = (train_X[num_cols] - means) / stds
    valid_X[num_cols] = (valid_X[num_cols] - means) / stds
    test_X[num_cols] = (test_X[num_cols] - means) / stds

    train_X = train_X.fillna(0)
    valid_X = valid_X.fillna(0)
    test_X = test_X.fillna(0)

    return train_X.to_numpy(dtype=float), valid_X.to_numpy(dtype=float), test_X.to_numpy(dtype=float), y_train, y_valid, y_test, train_X.columns.tolist(), means, stds


def fit_linear_regression(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
    return theta


def predict(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    return X_b @ theta


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def main():
    df = load_data()
    df = fill_missing(df)
    df = add_features(df)
    train, valid, test = time_split(df)
    X_train, X_valid, X_test, y_train, y_valid, y_test, feature_names, means, stds = build_matrix(train, valid, test)
    theta = fit_linear_regression(X_train, y_train)

    pred_train = predict(X_train, theta)
    pred_valid = predict(X_valid, theta)
    pred_test = predict(X_test, theta)

    results = {
        "train": metrics(y_train, pred_train),
        "valid": metrics(y_valid, pred_valid),
        "test": metrics(y_test, pred_test),
        "feature_count": len(feature_names),
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    with (ARTIFACT_DIR / "linear_regression_model.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "theta": theta.tolist(),
                "features": feature_names,
                "means": means.to_dict(),
                "stds": stds.to_dict(),
                "metrics": results,
            },
            f,
            indent=2,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
