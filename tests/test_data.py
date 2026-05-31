from __future__ import annotations

import pandas as pd

from energy_ml_app.data import add_date_features, build_model_table, clean_data, load_raw_data, temporal_split


def test_clean_data_standardizes_text_and_numbers() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "store_id": [" s001 "],
            "region": ["NORTHEAST"],
            "city": ["new york"],
            "store_type": ["urban"],
            "channel": ["in_store"],
            "product_category": ["beverage"],
            "promotion_type": ["discount"],
            "holiday_name": [None],
            "weather_event": [None],
            "season": ["winter"],
            "is_weekend": ["1"],
            "is_holiday": ["0"],
            "local_event_flag": ["0"],
            "weather_alert_flag": ["1"],
            "store_size_sqft": ["7400"],
            "employees_on_shift": ["15"],
            "foot_traffic": ["1670.95"],
            "ad_spend_usd": ["2014.76"],
            "discount_pct": ["6.2"],
            "competitor_price_index": ["92.01"],
            "temperature_c": ["3.06"],
            "humidity_pct": [None],
            "rainfall_mm": ["0.38"],
            "inventory_level": ["1671.04"],
            "stockout_flag": ["0"],
            "customer_rating": ["4.51"],
            "return_rate_pct": ["2.59"],
            "sales_lag_1": ["173548.28"],
            "sales_lag_7": ["173548.28"],
            "sales_lag_30": ["173548.28"],
            "sales_amount_usd": ["166897.42"],
        }
    )
    cleaned = clean_data(frame)
    assert cleaned["region"].iloc[0] == "Northeast"
    assert cleaned["store_size_sqft"].iloc[0] == 7400.0
    assert cleaned["sales_amount_usd"].iloc[0] == 166897.42


def test_feature_engineering_adds_time_columns() -> None:
    frame = load_raw_data().head(10)
    engineered = add_date_features(frame, frame["date"].min())
    assert {"day_of_week", "month", "quarter", "day_of_year", "days_since_start"}.issubset(engineered.columns)


def test_temporal_split_preserves_order() -> None:
    frame = build_model_table(load_raw_data().head(500))
    train, valid, test = temporal_split(frame)
    assert train["date"].max() <= valid["date"].min() or valid.empty
    assert valid["date"].max() <= test["date"].min() or test.empty

