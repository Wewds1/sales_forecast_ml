"""Prediction helpers used by the API and tests."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import CATEGORICAL_COLUMNS, DATE_COLUMN, NUMERIC_COLUMNS
from .data import add_date_features, build_model_table, clean_data
from .model import load_model_bundle


@lru_cache(maxsize=1)
def get_bundle() -> dict[str, object]:
    """Cache the model bundle so the API stays fast."""

    return load_model_bundle()


def build_prediction_frame(payload: dict[str, object]) -> pd.DataFrame:
    """Merge user input with defaults, then engineer the time features."""

    bundle = get_bundle()
    defaults = bundle["ui_defaults"]
    record = dict(defaults)
    record.update(payload)

    frame = pd.DataFrame([record])
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        frame[DATE_COLUMN] = pd.to_datetime(defaults[DATE_COLUMN])

    frame = clean_data(frame)
    frame = add_date_features(frame, pd.to_datetime(bundle["date_origin"]))

    feature_frame = frame[list(bundle["feature_columns"])]  # type: ignore[index]
    return feature_frame


def predict_payload(payload: dict[str, object]) -> dict[str, object]:
    """Run the saved model on a user payload and format the result."""

    bundle = get_bundle()
    feature_frame = build_prediction_frame(payload)
    prediction = float(bundle["model"].predict(feature_frame)[0])
    return {
        "prediction": round(prediction, 2),
        "currency": "USD",
        "feature_count": len(bundle["feature_columns"]),
        "metrics": bundle["metrics"]["test"],
        "date_range": bundle["date_range"],
        "used_inputs": feature_frame.iloc[0].to_dict(),
    }

