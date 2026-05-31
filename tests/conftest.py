from __future__ import annotations

import pytest

from energy_ml_app.config import MODEL_PATH
from energy_ml_app.model import fit_and_save_model
from energy_ml_app.service import get_bundle


@pytest.fixture(scope="session", autouse=True)
def ensure_model_bundle() -> None:
    if not MODEL_PATH.exists():
        fit_and_save_model()
    get_bundle.cache_clear()
    get_bundle()

