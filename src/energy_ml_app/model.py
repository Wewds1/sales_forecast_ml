"""Model training, evaluation, and artifact handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ARTIFACT_DIR, CATEGORICAL_COLUMNS, DATE_COLUMN, MODEL_PATH, NUMERIC_COLUMNS, TARGET_COLUMN
from .data import build_model_table, build_ui_defaults, build_ui_options, load_raw_data, temporal_split


def make_pipeline() -> Pipeline:
    """Build the preprocessing and regression pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = Ridge(alpha=2.0)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics."""

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only the model input columns from the engineered table."""

    return frame[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()


def summarize_coefficients(bundle: dict[str, object], limit: int = 15) -> list[dict[str, float]]:
    """Extract the strongest coefficients from the final model."""

    pipeline: Pipeline = bundle["model"]  # type: ignore[assignment]
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = pd.Series(estimator.coef_, index=feature_names).sort_values(key=lambda s: s.abs(), ascending=False)
    return [
        {"feature": str(name), "weight": float(weight)}
        for name, weight in coefficients.head(limit).items()
    ]


def fit_and_save_model() -> dict[str, object]:
    """Train the final model, evaluate it, and persist the artifact."""

    raw = load_raw_data()
    engineered = build_model_table(raw)
    date_origin = pd.to_datetime(engineered[DATE_COLUMN]).min()
    train, valid, test = temporal_split(engineered)

    train_x = build_feature_frame(train)
    valid_x = build_feature_frame(valid)
    test_x = build_feature_frame(test)
    y_train = train[TARGET_COLUMN].astype(float).to_numpy()
    y_valid = valid[TARGET_COLUMN].astype(float).to_numpy()
    y_test = test[TARGET_COLUMN].astype(float).to_numpy()

    baseline = DummyRegressor(strategy="median")
    baseline.fit(train_x, y_train)

    validation_model = make_pipeline()
    validation_model.fit(train_x, y_train)
    valid_pred = validation_model.predict(valid_x)

    final_train = pd.concat([train, valid], ignore_index=True)
    final_x = build_feature_frame(final_train)
    final_y = final_train[TARGET_COLUMN].astype(float).to_numpy()
    final_model = make_pipeline()
    final_model.fit(final_x, final_y)
    test_pred = final_model.predict(test_x)
    train_pred = final_model.predict(final_x)

    metrics = {
        "baseline_validation": evaluate_regression(y_valid, baseline.predict(valid_x)),
        "validation": evaluate_regression(y_valid, valid_pred),
        "train_final": evaluate_regression(final_y, train_pred),
        "test": evaluate_regression(y_test, test_pred),
    }

    artifact = {
        "model": final_model,
        "metrics": metrics,
        "feature_columns": list(train_x.columns),
        "date_origin": str(pd.Timestamp(date_origin).date()),
        "target_column": TARGET_COLUMN,
        "ui_defaults": build_ui_defaults(engineered),
        "ui_options": build_ui_options(engineered),
        "training_rows": int(len(engineered)),
        "date_range": {
            "start": pd.to_datetime(engineered[DATE_COLUMN]).min().strftime("%Y-%m-%d"),
            "end": pd.to_datetime(engineered[DATE_COLUMN]).max().strftime("%Y-%m-%d"),
        },
        "coefficients": summarize_coefficients({"model": final_model}),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    return artifact


def load_model_bundle(path: Path | None = None) -> dict[str, object]:
    """Load the persisted model artifact."""

    source = MODEL_PATH if path is None else path
    if not source.exists():
        raise FileNotFoundError(f"Model artifact not found at {source}")
    return joblib.load(source)
