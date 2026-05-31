"""FastAPI application entrypoint for the forecasting UI and API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import FIGURES_DIR, MODEL_PATH, STATIC_DIR
from .service import get_bundle, predict_payload


def create_app() -> FastAPI:
    app = FastAPI(
        title="Industrial Forecasting Studio",
        description="A minimal monochrome app for industrial demand forecasting.",
        version="0.1.0",
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if FIGURES_DIR.exists():
        app.mount("/reports/figures", StaticFiles(directory=FIGURES_DIR), name="figures")

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_ready": MODEL_PATH.exists()}

    @app.get("/api/meta")
    def meta() -> dict[str, object]:
        try:
            bundle = get_bundle()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "title": "Industrial Forecasting Studio",
            "target": bundle["target_column"],
            "date_range": bundle["date_range"],
            "metrics": bundle["metrics"],
            "ui_defaults": bundle["ui_defaults"],
            "ui_options": bundle["ui_options"],
            "feature_count": len(bundle["feature_columns"]),
            "coefficients": bundle["coefficients"],
            "figures": [
                "/reports/figures/01_target_distribution.png",
                "/reports/figures/02_actual_vs_predicted.png",
                "/reports/figures/03_residuals.png",
                "/reports/figures/04_top_coefficients.png",
            ],
        }

    @app.post("/api/predict")
    def predict(payload: dict[str, Any]) -> dict[str, object]:
        try:
            return predict_payload(payload)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
