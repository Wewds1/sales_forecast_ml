"""Centralized paths and constants for the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "sales_forecasting.csv"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "industrial_forecasting_model.joblib"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
STATIC_DIR = PROJECT_ROOT / "static"

TARGET_COLUMN = "sales_amount_usd"
DATE_COLUMN = "date"
RAW_INPUT_COLUMNS = [
    "date",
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

NUMERIC_RAW_COLUMNS = [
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

CATEGORICAL_COLUMNS = [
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
    "day_of_week",
]

NUMERIC_COLUMNS = [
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
    "month",
    "quarter",
    "day_of_year",
    "days_since_start",
]

EXCLUDED_COLUMNS = [
    TARGET_COLUMN,
    "gross_margin_pct",
    "profit_amount",
    "units_sold",
    "basket_size",
    "return_on_ad_spend",
    "store_name",
    "day_of_week",
]
