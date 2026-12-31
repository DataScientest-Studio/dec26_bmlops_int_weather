# Rain in Australia — End-to-End MLOps Pipeline

A production chain for next-day rain prediction (`RainTomorrow`) on the Kaggle *Weather Dataset (Rattle package)*:
data ingestion → training → versioned registry with automatic champion/challenger promotion → REST API → daily
orchestration. The focus is the chain around the model, not the model itself
(see [`references/design_decisions.md`](references/design_decisions.md) for the reasoning behind each choice).

## Architecture

```
                 ┌─────────────────────────── docker compose ───────────────────────────┐
  Airflow DAG    │  POST /data/ingest  ┌──────────── API container (FastAPI) ─────────┐  │
  (@daily) ──────┼────────────────────►│  SQLite  data/weather.db   (observations)    │  │
   1 ingest      │  POST /training/    │  XGBoost training + chronological split      │  │
   2 train       │                     │  MLflow  registry, alias @champion           │  │
   3 report      │                     │  POST /predict/  → serves @champion          │  │
                 │                     └──────────────────────────────────────────────┘  │
                 └────────────────────────────────────────────────────────────────────────┘
```

* **Data:** `src/data/` — `make_dataset.py` loads the history into SQLite (columns lower-cased);
  `daily_batches.py` simulates new days arriving (or fetches a recent day from Open-Meteo).
* **Model:** XGBoost on a scikit-learn preprocessing step; chronological train/test split (last 20 % of dates = test).
* **Registry:** every training run is logged in MLflow and registered. The new model is scored **and the current
  champion is re-scored on the same test set**; The `@champion` alias moves only if the candidate's ROC-AUC exceeds the champion's ROC-AUC by more than `min_delta`. The decision and reason are stored as run tags.
* **Serving:** `src/api/main.py` loads `models:/weather_aus_rain_classifier@champion`
  (falls back to the newest local `.pkl` if the registry is unreachable).
* **Orchestration:** `dags/weather_mlops_dag.py` — three tasks, all HTTP calls to the API.
* **Drift check (standalone for now):** `src/monitoring/drift_check.py` (Evidently).

## Quickstart — local (Windows PowerShell)

Python 3.10+ is required (MLflow 3).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt pytest httpx

# 1. put weatherAUS.csv in src\data\raw  (Kaggle: jsphyg/weather-dataset-rattle-package)
python -m src.data.split_csv            # writes weatherAUS_part_1..5.csv
python -m src.data.make_dataset         # loads part 1 (oldest 20 %) into data\weather.db

# 2. train + register + champion decision
python -m src.models.train_model

# 3. serve  (docs: http://127.0.0.1:8000/docs)
uvicorn src.api.main:app --reload

# 4. simulate new days, then retrain
python -m src.data.daily_batches step              # next day
python -m src.data.daily_batches step --days 30    # catch up a month
python -m src.models.train_model

# 5. MLflow UI (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Quickstart — Docker

```powershell
docker compose build
docker compose up -d api                  # first start loads the initial history automatically
docker compose up airflow-init            # once
docker compose up -d                      # Airflow UI: http://localhost:8080  (admin / admin)
```

Then unpause `weather_aus_etl_train_promote` in the Airflow UI and trigger it. API: http://localhost:8000/docs.
The container uses its own MLflow state (volume `mlflow_state`), separate from a local `mlflow.db`.
Set `INGEST_SOURCE: open_meteo` in `docker-compose.yaml` to feed the pipeline with live data instead of the simulation.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | active model source (500 if no model exists yet) |
| `POST /predict/` | `{"records": {...} or [...]}` with lower-case feature names → predictions + probabilities |
| `POST /training/` | train a challenger (`n_estimators`, `max_depth`); returns the champion decision |
| `POST /training/upload` | append a CSV of new observations, then train |
| `POST /data/ingest` | `{"source": "simulation" \| "open_meteo", "days": 1}` |
| `POST /model/reload` | reload the champion without restarting |
| `GET /monitoring/data-status` | rows, first/last date and stations in the database |

Example: `{"records": {"location": "Sydney", "humidity3pm": 85, "pressure3pm": 1002, "raintoday": "Yes"}}`.
Missing features are allowed (treated as missing values); unknown keys are ignored.

## Tests and CI

```powershell
pytest -q
```

The automated tests cover the daily simulation (continues after the last date, no duplicates, completes), the chronological
split, champion promotion (first model, weaker model rejected, champion re-scored on the candidate's test set,
`min_delta`) and the API (train, predict, upload, ingest). Tests run in a temporary folder and never touch your
database or `mlflow.db`. GitHub Actions (`.github/workflows/python-app.yml`) runs flake8 and pytest on `master` and
`merge`.

## Project organization

```
├── dags/                 Airflow DAG (ingest → train → report)
├── data/                 weather.db (generated, git-ignored)
├── models/               local .pkl fallback copies (generated)
├── references/           design_decisions.md
├── scripts/              PowerShell smoke tests for the API
├── src/
│   ├── api/main.py       FastAPI app
│   ├── config.py         paths and MLflow settings (override with env vars)
│   ├── data/             split_csv, make_dataset, daily_batches, raw/
│   ├── features/         build_features.py (SQL → features)
│   ├── models/           train_model.py, predict_model.py
│   ├── monitoring/       drift_check.py
│   └── visualization/
├── tests/                pytest suite
├── Dockerfile            Airflow image      Dockerfile.api   API image
├── docker-compose.yaml   api + Airflow (postgres, init, webserver, scheduler)
├── requirements-api.txt  runtime dependencies (Docker, CI)
└── requirements.txt      full environment incl. optional tooling
```

Environment variables: `WEATHER_DATA_DIR`, `WEATHER_MODEL_DIR`, `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`,
`MLFLOW_MODEL_NAME`, `SIMULATION_SOURCE_CSV`, `DATABASE_URL`.

## Monitoring (Track A)

_Work in progress: prediction log, outcome matching, per-region metrics, retraining rule. Available now:_
`GET /monitoring/data-status` (rows, date range and number of stations in the database).

## Modeling (Track B)

_Work in progress: baselines and backtesting, imbalance / calibration / threshold, global vs per-region models, features._

## Status against the project brief

| Level | Status |
|---|---|
| 1 — closed chain (ingest → train → deploy) | Done: SQLite ingestion, XGBoost, MLflow registry, API, Docker, Airflow DAG, tests, CI |
| 2 — scaling | Versioning and fair promotion done. Open: model-per-region study, class imbalance, calibration, versioned threshold, latency/cost measurements |
| 3 — feedback loop | Open: prediction logging and label collection, seasonal vs. real degradation, per-region monitoring, drift-triggered retraining (the Evidently script exists but is not wired in) |
| 4 — long horizons | Not started (baselines and sliding-window backtesting are the planned first step) |

## Known limitations

* One global model for all 49 stations; a single 1-day horizon.
* The decision threshold is the default 0.5 and the 22 % positive class is not rebalanced.
* The Airflow task retrains every day unconditionally (no drift or performance rule yet).
* `predict_model` falls back to the newest local `.pkl` if the registry is unreachable, which may be a model that was
  not promoted.
