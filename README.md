Project Name
==============================

This project is a starting Pack for MLOps projects based on the subject "movie_recommandation". It's not perfect so feel free to make some modifications on it.

Project Organization
------------

    ├── LICENSE
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── logs               <- Logs from training and predicting
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │   └── make_dataset.py
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   ├── visualization  <- Scripts to create exploratory and results oriented visualizations
    │   │   └── visualize.py
    │   └── config         <- Describe the parameters used in train_model.py and predict_model.py

--------
# Rain in Australia — End-to-End MLOps Pipeline

An end-to-end MLOps pipeline for binary rain prediction (`RainTomorrow`) built with **FastAPI**, **Scikit-Learn**, **SQLite**, and **MLflow** (experiment tracking, model registry, and `@champion` alias promotion).

---

## Project Architecture

* **Database Layer (`database/load_data.py` & `data/weather.db`):**
  * **Current Active Setup (SQLite):** Uses `sqlite:///data/weather.db` (table: `weather_data`) for fast, zero-dependency local development and single-process testing.
  * **Optional Production Target (PostgreSQL):** `database/load_data.py` supports `DATABASE_URL` (`postgresql://mlops:mlops@localhost:5432/weather_db`). Ensure `DATABASE_URL` matches across both `load_data.py` and `train_model.py` when switching backends.
* **Training & Registry (`src/models/train_model.py`):**
  * **Temporal Split:** Uses an `80%` train / `20%` test split sorted chronologically by `date` (preserving the latest observations for drift and backtesting experiments)[cite: 2].
  * **Preprocessing & Model Pipeline:** Scikit-Learn `Pipeline` combining `ColumnTransformer` (median imputation + standard scaling for numeric features; most-frequent imputation + one-hot encoding for categorical features) and `RandomForestClassifier(class_weight="balanced")`.
  * **MLflow Tracking & Champion/Challenger Promotion:** Logs hyperparameters, metrics (`accuracy`, `f1`, `roc_auc`), and registered model versions to `sqlite:///mlflow.db` (artifacts in `./mlruns`). Automatically promotes new versions to the `@champion` alias when `roc_auc >= champion_score`[cite: 2].
* **Dynamic Inference (`src/models/predict_model.py`):**
  * Loads `models:/weather_aus_rain_classifier@champion` from MLflow with in-memory caching and `force_reload` support.
  * Aligns missing feature columns to the expected schema before preprocessing.
  * Falls back cleanly to local `models/baseline_rf.joblib` if MLflow is unavailable.
* **REST API (`src/api/main.py`):** FastAPI service exposing `POST /training/` and `POST /predict/`.

---

## Project Progress

### Completed

* **Phase 1 — Foundations & API Serving**
  * [x] Data ingestion into SQLite (`data/weather.db`).
  * [x] Temporal train/test split and Scikit-Learn preprocessing + `RandomForestClassifier` pipeline.
  * [x] Functional FastAPI endpoints (`POST /training/` and `POST /predict/`).
* **Phase 2 — Experiment Tracking, Model Registry & Champion/Challenger**
  * [x] Configured MLflow tracking backend (`sqlite:///mlflow.db`) and local artifact store (`./mlruns`).
  * [x] Instrumented `src/models/train_model.py` (`log_and_compare_model`) to log parameters, metrics, and register versions under `weather_aus_rain_classifier`.
  * [x] Implemented automated Champion vs. Challenger comparison on `roc_auc` and `@champion` alias assignment.
  * [x] Updated `src/models/predict_model.py` to dynamically load `models:/weather_aus_rain_classifier@champion` with schema column alignment and local `joblib` fallback.
  * [x] Verified Python 3.9 compatibility across training and inference modules.

---

### Pending / Next Steps

* **Phase 2 — Final Verification & API Wiring**
  * [ ] Run a multi-configuration Champion vs. Challenger test (e.g., comparing `n_estimators=100, max_depth=12` vs. `n_estimators=200, max_depth=18`) to verify alias promotion and `challenger` tagging in the MLflow UI.
  * [ ] Trigger `load_champion_or_local_model(force_reload=True)` inside `POST /training/` in `src/api/main.py` so live `/predict/` calls immediately use newly promoted champions without restarting Uvicorn.
  * [ ] Expose configurable hyperparameters (`n_estimators`, `max_depth`) via CLI flags and `POST /training/` request payloads.
* **Phase 3 — Reproducibility, Orchestration & CI/CD**
  * [ ] Add data/pipeline versioning (e.g., DVC or scripted data refresh checks) and automated tests (`pytest`) for training, registry promotion, and API endpoints.
  * [ ] Containerize the FastAPI + MLflow workflow with Docker / Docker Compose.
  * [ ] Set up GitHub Actions CI checks (linting, unit tests, smoke inference tests).
* **Phase 4 — Monitoring & Data Drift Detection**
  * [ ] Use the held-out temporal test slice to simulate incoming production data and detect feature/prediction drift (e.g., Evidently AI).
  * [ ] Trigger automated retraining and Challenger evaluation when drift or performance degradation crosses defined thresholds.

---

## Quickstart (Windows PowerShell)

### 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1

### 2. Run Model Training & MLflow Registration
python -m src.models.train_model

### 3. Launch the MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --port 5000

### 4. Start the FastAPI Server
uvicorn src.api.main:app --reload --port 8000