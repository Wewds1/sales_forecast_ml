# Industrial Forecasting Studio

A polished monochrome ML app built with FastAPI, scikit-learn, and vanilla HTML/CSS/JavaScript.

The project uses the existing synthetic CSV in this repository as a realistic proxy for energy or manufacturing forecasting. The target remains `sales_amount_usd`, but the application is framed as an industrial demand forecasting workflow so it can be reused for operations, capacity planning, or similar tabular prediction problems.

## UI

The user interface is intentionally minimal:

- black-and-white visual style only
- no front-end framework
- a compact input form for forecasting drivers
- a result panel for the predicted value
- a metrics panel for holdout performance
- a figure gallery for model diagnostics

The UI lives in:

- [`static/index.html`](static/index.html)
- [`static/styles.css`](static/styles.css)
- [`static/app.js`](static/app.js)

## ML Workflow

The training flow is:

1. load `data/raw/sales_forecasting.csv`
2. clean category text and parse dates
3. engineer calendar features
4. split by time so the newest data stays untouched
5. fit a Ridge regression pipeline
6. compare it with a median baseline
7. save the final artifact for the app

The main modeling code lives in:

- [`src/energy_ml_app/data.py`](src/energy_ml_app/data.py)
- [`src/energy_ml_app/model.py`](src/energy_ml_app/model.py)
- [`scripts/train.py`](scripts/train.py)

## Dataset

The source dataset is:

- [`data/raw/sales_forecasting.csv`](data/raw/sales_forecasting.csv)

It contains 18,285 rows and 41 columns with a mix of:

- store and location fields
- weather signals
- promotional activity
- inventory and staffing values
- lagged sales features
- the target `sales_amount_usd`

The data is intentionally messy, with missing values, duplicate rows, and inconsistent category labels. That makes it a useful practice set for production-style cleaning and feature engineering.

## Figures

The project generates four figures in `reports/figures/`:

- `01_target_distribution.png`
- `02_actual_vs_predicted.png`
- `03_residuals.png`
- `04_top_coefficients.png`

They are created by:

- [`scripts/make_figures.py`](scripts/make_figures.py)
- [`src/energy_ml_app/reporting.py`](src/energy_ml_app/reporting.py)

These figures are also surfaced in the UI so the app feels like a real deployment artifact, not just a notebook demo.

## Backend

The backend is a FastAPI service that:

- serves the HTML/CSS/JS UI
- exposes `/health`
- exposes `/api/meta`
- exposes `/api/predict`
- loads the saved model artifact from `artifacts/industrial_forecasting_model.joblib`

The backend entrypoint is:

- [`src/energy_ml_app/app.py`](src/energy_ml_app/app.py)

## Notebooks

The notebooks are intentionally documented with markdown sections so they can teach the workflow instead of just executing code.

- [`notebooks/01_data_audit_and_feature_engineering.ipynb`](notebooks/01_data_audit_and_feature_engineering.ipynb)
- [`notebooks/02_modeling_and_evaluation.ipynb`](notebooks/02_modeling_and_evaluation.ipynb)

The notebook generator lives in:

- [`scripts/create_notebooks.py`](scripts/create_notebooks.py)

## Results

Final holdout performance from the saved artifact:

- MAE: `3064.95`
- RMSE: `3850.30`
- R2: `0.9322`

The model beats the baseline median predictor by a wide margin:

- baseline validation MAE: `10841.86`
- model validation MAE: `3087.12`

## Deployment

The app is containerized and listens on port `7000`.

### Local run

```bash
.\venv\Scripts\python.exe scripts\train.py
.\venv\Scripts\python.exe scripts\make_figures.py
.\venv\Scripts\python.exe -m uvicorn energy_ml_app.app:app --reload --port 7000
```

### Docker build and run

```bash
docker build -t industrial-forecasting-studio .
docker run --rm -p 7000:7000 industrial-forecasting-studio
```

Then open:

- `http://127.0.0.1:7000`

## Project Structure

```text
sales_forecasting/
|-- archive/
|-- artifacts/
|-- data/
|-- notebooks/
|-- reports/
|-- scripts/
|-- src/
|-- static/
|-- tests/
|-- Dockerfile
|-- README.md
|-- scratch.md
|-- pyproject.toml
`-- requirements.txt
```

## What I Learned

- how to turn a raw CSV into a clean modeling table
- how to prevent time leakage in forecasting splits
- how to package a model artifact for an API
- how to keep the UI simple without making it feel unfinished
- how to structure a project so notebooks, scripts, and app code reinforce each other

## How This Structure Reuses Well

This layout can be reused for almost any tabular ML project:

- swap the CSV in `data/raw/`
- update the feature lists in `src/energy_ml_app/config.py`
- replace the model in `src/energy_ml_app/model.py`
- keep the same app shell, tests, and Dockerfile
- regenerate notebooks and figures as the project evolves

That makes the repository a strong template for future forecasting, operations, or business analytics work.

## Notes on Git

The repository was initialized locally, the project was rebuilt in small commits, and the remote can be set to:

```bash
git remote add origin https://github.com/Wewds1/sales_forecast_ml.git
```

If the remote is configured and credentials are available, the next step is to push the finished branch.
