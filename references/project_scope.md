# Rain in Australia · Project scope

[merge-phase-2 · cf68f5c](https://github.com/DataScientest-Studio/dec26_bmlops_int_weather/tree/cf68f5ce9a88e396e431fa477e117345d23ca0bd) · 31 Dec 2026

✅ Integrated · 🟡 Partly integrated · ⬜ Pending

The branch status reflects the current implementation in `merge-phase-2`. Existing work on separate development branches will be reviewed jointly before deciding on integration and ownership.

**[DD]** marks details added from “Known weaknesses” and “Next steps” in [Design decisions](design_decisions.md).

## Phase 1 · Foundations · 8 Jan

| Task | Scope | Branch status | Owner |
|---|---|---|---|
| Objectives and key metrics | Mandatory | ✅ Predict `RainTomorrow` one day ahead. The full dataset covers 49 stations. Validation ROC-AUC determines model selection. | Samarpita / Daniel |
| Reproducible environment | Mandatory | ✅ Docker and CI install `requirements-api.txt`. Docker Compose and environment variables configure the services. Dependency versions are not fully pinned. | Samarpita / Daniel |
| Database and one-time import | Mandatory | ✅ The first of five chronological CSV parts loads 29,092 rows from 46 stations into SQLite (`weather_data`). Date–location pairs are unique. `POST /data/ingest` adds simulated daily batches or Open-Meteo observations. | Samarpita / Daniel |
| Baseline model and evaluation | Mandatory | ✅ `train_model.py` splits labelled data chronologically (about 80/20) before preprocessing each set separately. The gap defaults to one day and is configurable via `run_training(gap_days=...)`. Validation and `predict_model.py` align features with XGBoost’s training columns, even for unseen locations. | Samarpita / Daniel |
| Training and prediction API | Mandatory | ✅ `POST /training/` and `POST /training/upload` use the same pipeline. `POST /predict/` requires date and location per observation, preserves missing measurements and returns predictions, model version and optional probabilities for single or batch requests. | Samarpita / Daniel |
| Class imbalance and probability calibration (Level 2) | Optional | ⬜ MLflow records the rain frequency in both splits. Class weighting and probability calibration are pending. | — |
| Sliding-window backtesting (Level 4) | Optional | ⬜ Each run uses one chronological split. Sliding windows and comparisons with persistence and seasonal climatology are pending. | — |
| Neighbouring stations (Level 4) | Optional | ⬜ The model encodes station identity but does not use measurements from nearby stations. | — |
| Multi-horizon forecasts (Level 4) | Optional | ⬜ Only next-day rain is predicted. Longer horizons and uncertainty estimates for each horizon are pending. | — |

## Phase 2 · Tracking and versioning · 15 Jan

| Task | Scope | Branch status | Owner |
|---|---|---|---|
| MLflow experiment tracking | Mandatory | ✅ Each `Model_Training` run in `weather_aus_rain` logs XGBoost hyperparameters, the model and seven validation metrics (ROC-AUC, accuracy, precision, recall, F1, average precision and log loss). | Daniel |
| Model versioning | Mandatory | ✅ MLflow registers `weather_aus_rain_classifier` with a signature and input example. The pipeline identifies the version by run ID. The API keeps the cached champion if a reload fails. Without a champion, prediction returns HTTP 503. | Daniel |
| Compare models and tag the best | Mandatory | ✅ The first valid model becomes `champion`. Later candidates must beat the champion’s ROC-AUC on the same validation rows by more than `min_delta` (default 0). MLflow tags record the decision and reason. A failed comparison leaves the alias unchanged. | Samarpita / Daniel |
| Data versioning | Mandatory | 🟡 MLflow records training and validation dataset digests, date ranges, split ratio and gap. DVC snapshots and their hashes are still missing, so the exact datasets cannot be restored from these logs alone. | Daniel |
| Global vs regional models (Level 2) | Optional | ⬜ One global XGBoost model serves all stations. Comparison with regional models and their versioning and promotion are pending. | — |
| Versioned decision threshold (Level 2) | Optional | ⬜ **[DD]** Predictions use the default XGBoost threshold of 0.5. MLflow does not store a separate versioned threshold artefact. | — |

## Phase 3 · Orchestration and deployment · 29 Jan

| Task | Scope | Branch status | Owner |
|---|---|---|---|
| Docker microservices | Mandatory | ✅ Compose defines the API, PostgreSQL and Airflow services. No separate MLflow UI service. | Samarpita |
| Scheduled training with Airflow | Mandatory | ✅ The daily DAG ingests data, trains a model and reports the promotion decision. | Samarpita |
| Version datasets with DVC without Git | Mandatory | ⬜ Store dataset versions and log their DVC hashes in MLflow. **[DD]** Restore the exact dataset used by a previous run. | Daniel |
| Unit and integration tests | Optional | ✅ 45 tests passed locally on this branch snapshot. | Samarpita / Daniel |
| CI/CD with GitHub Actions | Optional | 🟡 Lint and tests run automatically. Docker builds and releases to Docker Hub are pending. | Samarpita |
| API authentication | Optional | ⬜ | — |
| Kubernetes | Optional | ⬜ | — |
| Service optimisation (Level 2) | Optional | ⬜ Measure and improve computation cost, latency and prediction freshness. | — |
| Sequential models (Level 4) | Optional | ⬜ Assess serving and retraining costs for a sequence model. | — |

## Phase 4 · Monitoring and maintenance · 5 Feb

| Task | Scope | Branch status | Owner |
|---|---|---|---|
| Drift detection with Evidently in Airflow | Mandatory | 🟡 Standalone script only. Airflow integration and MLflow reports and metrics are pending. | TBD |
| Store predictions with input features | Mandatory | ⬜ Samarpita reports prediction logging on another branch. Input features are still missing. | TBD |
| Retrain when needed | Mandatory | ⬜ This branch trains daily. Samarpita reports rule-based retraining on another branch. **[DD]** Use detected drift as a retraining trigger. | TBD |
| Prometheus and Grafana | Mandatory | ⬜ API monitoring, alerts and a Grafana webhook to trigger training. | TBD |
| Streamlit application | Mandatory | ⬜ Submit observations to the API and display predictions. | TBD |
| Technical documentation | Mandatory | 🟡 README, design decisions and contribution guide exist. Final review and diagram updates are pending. | Samarpita / Daniel |
| Outcome matching and production metrics (Level 3) | Optional | ⬜ Match predictions to next-day outcomes automatically. **[DD]** Calculate accuracy, Brier score and ROC-AUC over rolling windows. | — |
| Seasonal variation vs degradation (Level 3) | Optional | ⬜ Compare performance against a seasonal baseline. | — |
| Regional monitoring (Level 3) | Optional | ⬜ Track performance by climate zone to detect local failures. | — |
| Regional retraining rule (Level 3) | Optional | ⬜ **[DD]** Trigger retraining when a region’s performance falls below the range expected for that season. | — |

## Final presentation · Week of 15 Feb

| Task | Scope | Branch status | Owner |
|---|---|---|---|
| 15-minute presentation, 5-minute demo and 10-minute Q&A | Mandatory | ⬜ Both team members must participate in the presentation. | Samarpita / Daniel |
