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
  champion is re-scored on the same test set**; the alias `@champion` moves only if the candidate is at least as good
  (ROC-AUC, optional `min_delta`). The decision and reason are stored as run tags.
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
| `/monitoring/*` | data status, prediction log, outcome matching, production metrics (see Monitoring) |

Example: `{"records": {"location": "Sydney", "humidity3pm": 85, "pressure3pm": 1002, "raintoday": "Yes"}}`.
Missing features are allowed (treated as missing values); unknown keys are ignored.

## Tests and CI

```powershell
pytest -q
```

63 tests cover the daily simulation (continues after the last date, no duplicates, completes), the chronological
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

**Prediction log and outcome matching** (`src/monitoring/prediction_log.py`, table `prediction_log` in `data/weather.db`):

* Every `POST /predict/` is logged with the model version. Send `date` and `location` in the record so the outcome
  can be matched later; without a date the prediction is logged but cannot be evaluated. Disable with
  `PREDICTION_LOGGING=off`. A logging error never breaks a prediction.
* `is_forecast = 1` means the prediction was made **before** the label for that date was in the database. Only
  forecasts count in the default metrics; predictions for dates that were already labelled (demos, backfills) are
  logged but excluded (`?include_backfill=true` shows them).
* **Daily loop in the DAG:** ingest a day → the *current* champion predicts that day (`/monitoring/score-new-rows`)
  → outcomes are matched (`/monitoring/match-outcomes`) → only then the model is retrained. So every logged
  prediction comes from a model that had not seen that day.
* `pending` in the summary = forecasts whose label is still unknown (the source has no `RainTomorrow` for some days).

| Endpoint | Purpose |
|---|---|
| `GET /monitoring/data-status` | rows, date range and stations in the database |
| `POST /monitoring/score-new-rows` | predict newly ingested rows with the champion and log them |
| `POST /monitoring/match-outcomes` | attach actual outcomes to logged predictions |
| `GET /monitoring/prediction-log/summary` | production accuracy, Brier score, ROC-AUC, overall and by model version |
| `POST /monitoring/retrain-decision` | today's retraining decision (train / skip) with the reason; stored. `GET /monitoring/retrain-decisions` lists the history |
| `GET /monitoring/prediction-log/degradation` | real degradation vs expected seasonal variation, per region (`?same_season=false`, `?recent_days=30`) |
| `GET /monitoring/prediction-log/segments` | the same metrics per region (`?by=location` per station, `?since=YYYY-MM-DD`, `?min_n=30`) |

**Per-region monitoring** (`src/monitoring/segments.py`, groups in `src/monitoring/regions.py`): an acceptable
overall score can hide a climate zone that has collapsed, so every region is evaluated on its own. The 49 stations
are grouped into 9 regions (our own coarse grouping, editable, not an official classification). Per region: n,
accuracy with a 95 % interval, ROC-AUC, Brier score and Brier skill (vs always predicting the region's own rain
frequency). Status: `insufficient_data` (< `min_n` matched forecasts, default 30: no judgement), `attention`
(Brier skill <= 0, or the accuracy interval lies entirely below the overall accuracy) or `ok`. The DAG report lists
`regions_needing_attention`. These rules are a first version; separating real degradation from normal seasonal
variation is the next step.

**Seasonal variation vs real degradation** (`src/monitoring/degradation.py`, `climatology.py`): accuracy and Brier
score move with the season and with how often it rains, so a plain threshold raises false alarms (for example, in the
tropical dry season the raw Brier score halves while the model is actually worse than the baseline). Each matched
forecast therefore also stores the **seasonal climatology** probability for that station (rain frequency at the same
time of year in earlier years, using only dates before the forecast), and the model is judged by its Brier skill score
against it. A region's recent window (default 30 days) is compared with the same time of year in earlier years
(`same_season_earlier_years`; in the first year of production it falls back to `all_earlier`, which is less reliable
and is reported as such). Significance comes from a bootstrap over days.

| Status | Meaning |
|---|---|
| `degraded` | skill fell by >= 0.05 and z <= -2: real degradation |
| `seasonal_variation` | raw Brier got significantly worse but the skill did not: the season is harder, the model is fine |
| `improved` / `stable` | skill rose significantly / no significant change |
| `insufficient_data` | fewer than 10 recent or 20 reference days |

Measured on a 5-year simulation (2010-2015, 82,000 matched forecasts, one check every 61 days): with the same-season
reference 5 % of checks said `degraded`, in line with the z >= 2 threshold; comparing with all earlier days instead
gave 18 %. Even so, about one check in twenty is a false alarm, so **a retraining rule should require the status to
persist** over several checks rather than react to one. In very dry seasons the baseline error is tiny and the data too
thin to judge a region, which shows as a wide, non-significant change.

**Retraining rule** (`src/monitoring/retrain_policy.py`): the DAG no longer retrains every day. Each data day the API
decides (`POST /monitoring/retrain-decision`), stores the decision with its reason (table `retrain_decisions`) and every
training with its trigger (table `training_events`). Rules, in this order:

1. no training recorded yet -> **train**;
2. a region (or the overall model) was `degraded` on **3 consecutive checks** and the last training is at least **14 days**
   old -> **train** (`persistent_degradation`); if it is younger, wait (`gap_not_elapsed`);
3. last training is **90 days** old or more -> **train** (`scheduled_fallback`);
4. otherwise **skip**.

Checks made before the last training do not count (a new model starts clean), and by default only degradation measured
against the same season of earlier years counts (`RETRAIN_REQUIRE_SAME_SEASON`), so the first year relies on the 90-day
fallback. Settings: `RETRAIN_CONSECUTIVE_CHECKS`, `RETRAIN_MIN_GAP_DAYS`, `RETRAIN_FALLBACK_DAYS`. Days are data days, so
the rule behaves the same in the simulation and in production. A retrain never lowers quality: the new model must still
beat the champion on the same test set to be promoted.

Replay on 734 simulated days (2010-08 to 2012-09, daily checks): **18 trainings instead of 734** (one per 41 days):
12 for persistent degradation, 5 scheduled fallbacks, 1 first training; 8 of the 18 new models beat the champion (4 of the 12 degradation-triggered ones).
Production Brier score was the same as with a fixed 8-week retraining schedule (0.116 in 2011). Limitation: when a
degradation persists, the rule retrains every 14 days even if retraining does not fix it (several 14-day repeats appear
in the replay); a back-off after an unsuccessful retrain is a possible next step.

_Next (Track A): latency measurements, optional back-off after an unsuccessful retrain._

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
