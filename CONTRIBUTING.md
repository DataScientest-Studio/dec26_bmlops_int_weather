# Working together

Two tracks, each owning its own files, so we can work in parallel with few merge conflicts.

| Track | Owner | Scope | Owns |
|---|---|---|---|
| A — production & monitoring | Samarpita | prediction log, outcome matching, per-region metrics, seasonal vs real degradation, retraining rule, latency | `src/monitoring/`, `src/api/monitoring_routes.py`, `dags/`, `docker-compose.yaml`, `Dockerfile*` |
| B — modeling & evaluation | Daniel | baselines + backtest, imbalance / calibration / threshold, global vs per-region, features, multi-horizon | `src/models/`, `src/features/`, `notebooks/`, `references/` |

Shared files (`src/api/main.py`, `src/config.py`, `README.md`, `requirements-api.txt`, `.github/`): keep edits small
and separate. README: Track A edits "Monitoring", Track B edits "Modeling".

## Contract between the tracks

* `POST /predict/` returns `predictions`, `probabilities` and `model_version`. Track A logs these; it does not depend on
  how the model was built.
* Track B decides what gets registered in MLflow (calibrated model, threshold, features) under the same registry name
  and `@champion` alias. If the shape of the registered model changes, tell Track A.

## Git workflow

1. `git switch merge-phase-2 && git pull`
2. `git switch -c feat/<name>-<topic>` (e.g. `feat/daniel-baselines`)
3. Commit small, add a test with each feature, run `pytest -q` and push.
4. Open a pull request into `merge-phase-2`; the other person reviews; CI must be green before merging.
5. Pull `merge-phase-2` into your branch at the start of every session.

`merge` is the reviewed Phase 1 version and goes to `master` once both agree. Do not commit new features to it.
