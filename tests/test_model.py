from __future__ import annotations

from pathlib import Path

from energy_ml_app.config import MODEL_PATH
from energy_ml_app.data import load_raw_data
from energy_ml_app.model import fit_and_save_model, load_model_bundle
from energy_ml_app.service import build_prediction_frame, predict_payload


def test_training_creates_artifact() -> None:
    artifact = fit_and_save_model()
    assert MODEL_PATH.exists()
    assert artifact["metrics"]["test"]["rmse"] > 0


def test_prediction_frame_uses_expected_columns() -> None:
    bundle = load_model_bundle()
    payload = bundle["ui_defaults"]
    frame = build_prediction_frame(payload)
    assert list(frame.columns) == bundle["feature_columns"]


def test_prediction_returns_value() -> None:
    bundle = load_model_bundle()
    result = predict_payload(bundle["ui_defaults"])
    assert result["prediction"] > 0

