"""Data loading, cleaning, and feature engineering utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .config import CATEGORICAL_COLUMNS, DATE_COLUMN, NUMERIC_RAW_COLUMNS, RAW_DATA_PATH, RAW_INPUT_COLUMNS, TARGET_COLUMN


def normalize_text(value: object) -> object:
    """Normalize noisy category labels while preserving missing values."""

    if pd.isna(value):
        return np.nan
    cleaned = str(value).strip().replace("_", " ").replace("-", " ")
    cleaned = " ".join(cleaned.split())
    return cleaned.title()


def coerce_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Force selected columns to numeric values where possible."""

    output = frame.copy()
    for column in columns:
        if column in output.columns:
            output[column] = pd.to_numeric(output[column], errors="coerce")
    return output


def load_raw_data(path: str | None = None) -> pd.DataFrame:
    """Load the synthetic operations dataset from CSV."""

    source = RAW_DATA_PATH if path is None else path
    frame = pd.read_csv(source)
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    frame = frame.drop_duplicates().sort_values([DATE_COLUMN, "store_id"]).reset_index(drop=True)
    return frame


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardize text categories and coerce numeric inputs."""

    output = frame.copy()
    if DATE_COLUMN in output.columns:
        output[DATE_COLUMN] = pd.to_datetime(output[DATE_COLUMN], errors="coerce")

    for column in CATEGORICAL_COLUMNS + ["day_of_week"]:
        if column in output.columns:
            output[column] = output[column].map(normalize_text)

    numeric_candidates = list(NUMERIC_RAW_COLUMNS)
    numeric_candidates += [TARGET_COLUMN]
    output = coerce_numeric(output, numeric_candidates)
    return output


def add_date_features(frame: pd.DataFrame, date_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Create time features used by the forecasting model."""

    output = frame.copy()
    output[DATE_COLUMN] = pd.to_datetime(output[DATE_COLUMN], errors="coerce")
    if date_origin is None:
        date_origin = output[DATE_COLUMN].min()
    output["day_of_week"] = output[DATE_COLUMN].dt.day_name().str.slice(0, 3).map(normalize_text)
    output["month"] = output[DATE_COLUMN].dt.month
    output["quarter"] = output[DATE_COLUMN].dt.quarter
    output["day_of_year"] = output[DATE_COLUMN].dt.dayofyear
    output["days_since_start"] = (output[DATE_COLUMN] - pd.Timestamp(date_origin)).dt.days
    return output


def build_model_table(frame: pd.DataFrame, date_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return the cleaned, feature-engineered model table."""

    output = clean_data(frame)
    output = add_date_features(output, date_origin=date_origin)
    output = output.sort_values([DATE_COLUMN, "store_id"]).reset_index(drop=True)
    return output


def temporal_split(frame: pd.DataFrame, train_share: float = 0.70, valid_share: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the data by unique dates to preserve ordering."""

    ordered_dates = pd.Index(pd.to_datetime(frame[DATE_COLUMN].dropna().sort_values().unique()))
    train_cut = ordered_dates[int(len(ordered_dates) * train_share)]
    valid_cut = ordered_dates[int(len(ordered_dates) * (train_share + valid_share))]

    train = frame[frame[DATE_COLUMN] <= train_cut].copy()
    valid = frame[(frame[DATE_COLUMN] > train_cut) & (frame[DATE_COLUMN] <= valid_cut)].copy()
    test = frame[frame[DATE_COLUMN] > valid_cut].copy()
    return train, valid, test


def build_ui_defaults(frame: pd.DataFrame) -> dict[str, object]:
    """Create stable defaults for the front-end form."""

    defaults: dict[str, object] = {}
    numeric_columns = [
        "is_weekend",
        "is_holiday",
        "local_event_flag",
        "weather_alert_flag",
        "store_size_sqft",
        "employees_on_shift",
        "foot_traffic",
        "ad_spend_usd",
        "discount_pct",
        "competitor_price_index",
        "temperature_c",
        "humidity_pct",
        "rainfall_mm",
        "inventory_level",
        "stockout_flag",
        "customer_rating",
        "return_rate_pct",
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_30",
    ]

    for column in numeric_columns:
        defaults[column] = float(frame[column].median())

    categorical_columns = [
        "store_id",
        "region",
        "city",
        "store_type",
        "channel",
        "product_category",
        "promotion_type",
        "holiday_name",
        "weather_event",
        "season",
    ]
    for column in categorical_columns:
        defaults[column] = str(frame[column].mode(dropna=True).iloc[0])

    defaults["date"] = pd.to_datetime(frame[DATE_COLUMN]).max().strftime("%Y-%m-%d")
    return defaults


def build_ui_options(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Collect sorted dropdown choices for the UI."""

    options: dict[str, list[str]] = {}
    categorical_columns = [
        "store_id",
        "region",
        "city",
        "store_type",
        "channel",
        "product_category",
        "promotion_type",
        "holiday_name",
        "weather_event",
        "season",
    ]
    for column in categorical_columns:
        options[column] = (
            frame[column]
            .dropna()
            .astype(str)
            .sort_values()
            .drop_duplicates()
            .tolist()
        )
    return options
