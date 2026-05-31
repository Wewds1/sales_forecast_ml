"""Create the figures used in the README and app."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import DATE_COLUMN, FIGURES_DIR, MODEL_PATH, NUMERIC_COLUMNS, TARGET_COLUMN
from .data import build_model_table, load_raw_data, temporal_split
from .model import build_feature_frame, load_model_bundle


def _style() -> None:
    plt.style.use("grayscale")
    sns.set_theme(style="whitegrid", context="talk")


def build_figures() -> None:
    """Render the canonical project figures."""

    _style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data()
    engineered = build_model_table(raw)
    bundle = load_model_bundle()
    date_origin = pd.to_datetime(bundle["date_origin"])
    train, valid, test = temporal_split(engineered)
    test_x = build_feature_frame(test)
    test_y = test[TARGET_COLUMN].astype(float).to_numpy()
    test_pred = bundle["model"].predict(test_x)
    residuals = test_y - test_pred

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(engineered[TARGET_COLUMN], bins=40, color="black", ax=ax)
    ax.set_title("Target Distribution")
    ax.set_xlabel("sales_amount_usd")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(test_y, test_pred, s=10, c="black", alpha=0.45)
    bounds = [min(test_y.min(), test_pred.min()), max(test_y.max(), test_pred.max())]
    ax.plot(bounds, bounds, linestyle="--", color="black", linewidth=1)
    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Actual sales_amount_usd")
    ax.set_ylabel("Predicted sales_amount_usd")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(residuals, bins=40, color="black", ax=ax)
    ax.set_title("Residual Distribution")
    ax.set_xlabel("actual - predicted")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_residuals.png", dpi=160)
    plt.close(fig)

    coefficients = pd.DataFrame(bundle["coefficients"])
    fig, ax = plt.subplots(figsize=(10, 6))
    coefficients = coefficients.iloc[::-1]
    ax.barh(coefficients["feature"], coefficients["weight"], color="black")
    ax.set_title("Top Coefficients")
    ax.set_xlabel("weight")
    ax.set_ylabel("feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_top_coefficients.png", dpi=160)
    plt.close(fig)
