"""Generate the documented notebooks used to explain the project."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def build_data_audit_notebook() -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Data Audit and Feature Engineering\n\n"
            "This notebook walks through the dataset that powers the industrial forecasting app. "
            "The goal is to show how the raw CSV becomes a cleaned, time-aware modeling table."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Project framing\n\n"
            "The dataset is synthetic, but it behaves like a realistic operations table. "
            "We use it as a proxy for energy or manufacturing demand forecasting because it contains "
            "time, location, weather, promotion, and lagged-performance signals."
        ),
        nbf.v4.new_code_cell(
            "from energy_ml_app.data import load_raw_data, build_model_table\n"
            "raw = load_raw_data()\n"
            "raw.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. What is messy in the source data?\n\n"
            "The dataset includes missing values, duplicate records, and inconsistent category labels. "
            "That is intentional. A production workflow has to survive exactly this kind of noise."
        ),
        nbf.v4.new_code_cell(
            "raw.isna().sum().sort_values(ascending=False).head(10)"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Cleaning strategy\n\n"
            "The cleaning step standardizes category text, parses dates, and coerces numeric fields. "
            "We also remove duplicates and sort by time so the model keeps the forecasting order intact."
        ),
        nbf.v4.new_code_cell(
            "cleaned = build_model_table(raw)\n"
            "cleaned[['date', 'store_id', 'region', 'channel', 'season']].head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Time features\n\n"
            "The app derives calendar features from the date instead of trusting the raw columns alone. "
            "This keeps the modeling logic deterministic and makes inference easier to reproduce."
        ),
        nbf.v4.new_code_cell(
            "cleaned[['day_of_week', 'month', 'quarter', 'day_of_year', 'days_since_start']].head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Why this notebook matters\n\n"
            "This audit notebook is the first layer of project documentation. It shows where the model data comes from, "
            "what was cleaned, and which features are considered safe for prediction."
        ),
    ]
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    with (NOTEBOOK_DIR / "01_data_audit_and_feature_engineering.ipynb").open("w", encoding="utf-8") as handle:
        nbf.write(notebook, handle)


def build_modeling_notebook() -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Modeling and Evaluation\n\n"
            "This notebook shows how the cleaned data becomes a trained forecasting model, how the holdout split works, "
            "and how the final artifact is prepared for the FastAPI app."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Load and prepare the training table\n\n"
            "The code below mirrors the production training script. Keeping the notebook aligned with the scripts "
            "makes the project easier to maintain."
        ),
        nbf.v4.new_code_cell(
            "from energy_ml_app.config import TARGET_COLUMN\n"
            "from energy_ml_app.data import load_raw_data, build_model_table, temporal_split\n"
            "from energy_ml_app.model import build_feature_frame, fit_and_save_model\n"
            "\n"
            "raw = load_raw_data()\n"
            "table = build_model_table(raw)\n"
            "train, valid, test = temporal_split(table)\n"
            "(train.shape, valid.shape, test.shape)"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Train the final artifact\n\n"
            "The app uses a Ridge regression pipeline with imputation, scaling, and one-hot encoding. "
            "The training function saves the bundle that the API loads at runtime."
        ),
        nbf.v4.new_code_cell(
            "artifact = fit_and_save_model()\n"
            "artifact['metrics']"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Why the final fit uses train + validation\n\n"
            "Once the model choice is confirmed, the final artifact is retrained on the combined train/validation set "
            "so it can use as much historic information as possible before evaluation on the untouched test split."
        ),
        nbf.v4.new_code_cell(
            "final_features = build_feature_frame(table)\n"
            "final_features.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. How to read the metrics\n\n"
            "- MAE is the average absolute error.\n"
            "- RMSE penalizes larger misses more heavily.\n"
            "- R2 estimates how much variation the model explains.\n\n"
            "These are the numbers the README and UI surface so the project can be reviewed quickly."
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Deployment takeaway\n\n"
            "The notebook is not the deployment artifact. It is the teaching and exploration layer. "
            "The artifact saved by the script is what the Docker container loads."
        ),
    ]
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    with (NOTEBOOK_DIR / "02_modeling_and_evaluation.ipynb").open("w", encoding="utf-8") as handle:
        nbf.write(notebook, handle)


def main() -> None:
    build_data_audit_notebook()
    build_modeling_notebook()


if __name__ == "__main__":
    main()

