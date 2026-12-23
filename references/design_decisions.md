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
| Model | XGBoost on a scikit-learn preprocessing step | Gradient boosting handles missing values (up to ≈ 48 % missing in some columns) and mixed features with little tuning; the brief points at gradient boosting. The brief says the model matters less than the chain |
| Validation | Chronological split: oldest 80 % of dates train, newest 20 % test | A random split leaks the future (weather is autocorrelated) and would overstate performance |
| Metric | ROC-AUC (accuracy and F1 also logged) | Independent of the threshold and robust to the 78/22 imbalance; accuracy alone would reward always answering "no rain" |
| Storage | SQLite file | Enough for ~150k rows and a single writer; zero infrastructure. Only the API container touches it |
| Registry | MLflow (SQLite backend), alias `@champion` | Versions, metrics, parameters and the promotion decision are all inspectable; the API serves by alias, so promotion needs no redeploy |
| Promotion rule | Candidate and current champion are scored **on the same test set**; promote if candidate ≥ champion + `min_delta` | Stored metrics of an old champion come from an older, smaller test period and are not comparable with a new one. Re-scoring removes that bias |
| Serving | FastAPI, model cached in memory, `/model/reload` | Simple, typed inputs, auto-generated docs; reload picks up a promotion without a restart |
| Orchestration | Airflow `@daily`: ingest → train → report, all through the API | One owner for data and models (the API) avoids shared files between containers and keeps the Airflow image minimal |
| Data feed | Simulation: each run adds the next calendar day after the latest date in the database | Stateless and repeatable; it re-creates what production would see (one new day per day) |
| Tests / CI | pytest on synthetic data in a temp folder; flake8; GitHub Actions | Protects the promotion rule and the simulation, which are the pieces that would silently go wrong |

## Known weaknesses (honest list)

1. Retraining is unconditional (daily). A defined rule — drift or a drop in per-region performance — is Level 3.
2. The threshold (0.5), calibration and class imbalance are untouched (Level 2).
3. Drift detection exists as a standalone Evidently script and is not part of the pipeline.
4. Predictions are not logged, so production performance cannot yet be measured against the next day's actual label.
5. No baseline (e.g. "same as today") is compared; without it we cannot show the model adds value.
6. The `.pkl` fallback can serve a non-promoted model if the registry is unavailable.

## Next steps (in order ?? - upto discussion)

1. Log every prediction; join to the actual `RainTomorrow` the next day; compute rolling metrics.
2. Per-region metrics and a retraining rule driven by them (seasonal baseline to avoid reacting to normal seasonality).
3. Imbalance handling, calibration and a versioned threshold artifact.
4. Persistence and "same as today" baselines with a sliding-window backtest.
