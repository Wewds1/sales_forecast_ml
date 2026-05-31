"""Train the forecasting model and write the reusable artifact."""

from __future__ import annotations

from energy_ml_app.model import fit_and_save_model


def main() -> None:
    artifact = fit_and_save_model()
    print("Model saved to artifacts/industrial_forecasting_model.joblib")
    print(artifact["metrics"])


if __name__ == "__main__":
    main()

