# Design decisions (Level 1) and what will be done later

This file records each choice, why we made it, and what it costs.

## Scope

| Decision | Choice | Why | Cost / trade-off |
|---|---|---|---|
| Target | `RainTomorrow` (rain ≥ 1 mm) | It is the dataset's native label, so labels arrive automatically every day — this is what makes a later feedback loop possible | Binary only; no amount or temperature |
| Horizon | 1 day | Simplest closed chain; the label for today's prediction is known tomorrow | No multi-horizon uncertainty (Level 4) |
| Granularity | One global model, `location` as a feature | One model to version, promote, serve and monitor. 49 stations would mean 49 registries and many thin training sets | A region with a different climate may be served worse; per-region metrics are needed before claiming otherwise (planned, Level 3) |
| Data | Kaggle weatherAUS (145,460 rows, 49 locations, 2007-11 → 2017-06), 22.4 % positive class | Reference dataset of the brief; Open-Meteo is wired as a live alternative source | Historic data, so the "present" is simulated |

## Pipeline

| Decision | Choice | Why |
|---|---|---|
| Model | XGBoost classifier with pandas-based preprocessing | Handles missing values natively and requires no feature scaling. Default hyperparameters are centrally defined in `src/config.py` and can be overridden during training. |
| Validation | Chronological split with approximately 80% training and 20% validation data. All observations from the same calendar day remain in the same partition. | Simulates forecasting future observations using historical data and prevents observations from the same date appearing in both partitions. |
| Temporal gap | A configurable gap between training and validation, defaulting to one calendar day. | Accounts for the forecast horizon of RainTomorrow and prevents training labels from overlapping with the validation period. |
| Preprocessing | Training and validation data are preprocessed independently after the chronological split. | Prevents information about future categories from influencing the training feature schema. |
| Metric | ROC-AUC as primary model selection metric | Measures discrimination across classification thresholds. Accuracy, precision, recall, F1, average precision and log loss provide additional insights into classification performance and probability quality. |
| Storage | SQLite file | Enough for ~150k rows and a single writer; zero infrastructure. Only the API container touches it |
| Registry | MLflow (SQLite backend), alias `@champion` | Versions, metrics, parameters and the promotion decision are all inspectable; the API serves by alias, so promotion needs no redeploy |
| Promotion rule | Compare candidate and champion on the same validation dataset. Promote only if the candidate score exceeds the champion score plus `min_delta`. | Ensures a fair comparison on identical observations. Equal performance or a failed champion evaluation leaves the current champion unchanged. |
| Serving | FastAPI, model cached in memory, `/model/reload` | Simple, typed inputs, auto-generated docs; reload picks up a promotion without a restart |
| Orchestration | Airflow `@daily`: ingest → train → report, all through the API | One owner for data and models (the API) avoids shared files between containers and keeps the Airflow image minimal |
| Data feed | Simulation: each run adds the next calendar day after the latest date in the database | Stateless and repeatable; it re-creates what production would see (one new day per day) |
| Tests / CI | pytest on synthetic data in a temp folder; flake8; GitHub Actions | Protects the promotion rule and the simulation, which are the pieces that would silently go wrong |

## Experiment tracking and model versioning

### Experiment tracking

MLflow tracks each training execution within a dedicated run.
Manual logging provides explicit control over the parameters,
metrics and datasets recorded during training.

The following information is tracked:

- XGBoost hyperparameters
- Classification metrics
- Training and validation datasets with their respective digests
- Training and validation date ranges
- Training split ratio
- Positive class proportion in both datasets
- Champion comparison score and promotion decision, where applicable

### Model Registry

Each newly trained model is registered as a separate model version.
The registered version is identified using its training run ID
to avoid selecting an unrelated version during concurrent training.

The `champion` alias identifies the model selected for production.

### Model signature and input example

Each model registered through the training pipeline includes a model
signature and an input example containing five preprocessed observations.

The signature documents the expected input features, their data types
and the prediction output format.

An automated test verifies that the registered model can successfully
generate predictions using its stored input example.

## Known weaknesses (honest list)

1. Retraining is unconditional (daily). A defined rule — drift or a drop in per-region performance — is Level 3.
2. The threshold (0.5), calibration and class imbalance are untouched (Level 2).
3. Drift detection exists as a standalone Evidently script and is not part of the pipeline.
4. Predictions are not logged, so production performance cannot yet be measured against the next day's actual label.
5. No baseline (e.g. "same as today") is compared; without it we cannot show the model adds value.
6. The `.pkl` fallback can serve a non-promoted model if the registry is unavailable.
7. MLflow tracks dataset metadata and digests. Full dataset versioning and reproducible dataset retrieval using DVC are planned for Phase 3.

## Next steps (in order ?? - upto discussion)

1. Log every prediction; join to the actual `RainTomorrow` the next day; compute rolling metrics.
2. Per-region metrics and a retraining rule driven by them (seasonal baseline to avoid reacting to normal seasonality).
3. Imbalance handling, calibration and a versioned threshold artifact.
4. Persistence and "same as today" baselines with a sliding-window backtest.
