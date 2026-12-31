
"Train a model."

from contextlib import nullcontext
from datetime import datetime, timezone
import joblib
from math import isfinite
import os
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.config import (
    MLFLOW_ARTIFACT_ROOT,
    MLFLOW_TRACKING_URI,
    PATH_MODEL_DIR,
    XGBOOST_PARAMS_DEFAULT,
    TEMPORAL_GAP_DAYS_DEFAULT,
)
from src.features.build_features import load_db, preprocess_data


def _score(model, X, y) -> Dict[str, float]:
    """Evaluate rain predictions on a dataset containing both classes."""

    # Ensure both classes are present for ROC-AUC calculation
    if set(y) != {0, 1}:
        raise ValueError("ROC-AUC requires both classes (0 and 1).")

    # Align features with training data
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        X = X.reindex(columns=list(cols), fill_value=0)

    # Generate predictions and probabilities
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    # Calculate evaluation metrics
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred)),
        "roc_auc": float(roc_auc_score(y, y_prob)),
        "average_precision": float(average_precision_score(y, y_prob)),
        "log_loss": float(log_loss(y, y_prob)),
    }


def _start_mlflow_run(run_name: str):
    """Start an MLflow run in the weather forecasting experiment."""

    # Configure tracking URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Create experiment if it does not exist
    experiment = "weather_aus_rain"

    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment,
            artifact_location=Path(MLFLOW_ARTIFACT_ROOT).resolve().as_uri(),
        )

    # Set active experiment
    mlflow.set_experiment(experiment)

    return mlflow.start_run(run_name=run_name)


def _log_dataset(X, y, context: str):
    """Log the features and target as an input of the active MLflow run."""

    # Combine features and target
    df = X.assign(RainTomorrow=y)

    # Create MLflow dataset
    dataset = mlflow.data.from_pandas(
        df,
        targets="RainTomorrow",
        name=f"weather_{context}"
    )

    # Link dataset to active MLflow run
    mlflow.log_input(dataset, context=context)


def _log_split_metadata(train, val, train_ratio, gap_days):
    """Log observation periods, the configured split and positive class ratios."""

    # Log split configuration and observation periods
    mlflow.log_params({
        "train_ratio": train_ratio,
        "gap_days": gap_days,
        "train_start_date": train["Date"].min().date().isoformat(),
        "train_end_date": train["Date"].max().date().isoformat(),
        "validation_start_date": val["Date"].min().date().isoformat(),
        "validation_end_date": val["Date"].max().date().isoformat(),
    })

    # Log class distribution
    mlflow.log_metrics({
        "train_positive_ratio": float(train["RainTomorrow"].mean()),
        "validation_positive_ratio": float(val["RainTomorrow"].mean()),
    })


def register_and_maybe_promote_champion(
    model,
    X_test=None,
    y_test=None,
    artifact_path: str = "model",
    metric_name: str = "roc_auc",
    min_delta: float = 0.0,
    force_promote: bool = False,
    run=None,
    input_example=None,
) -> dict:
    """Register a candidate and compare it with the current champion."""

    model_name = os.getenv(
        "MLFLOW_MODEL_NAME", "weather_aus_rain_classifier"
    )
    alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")

    has_test = X_test is not None and y_test is not None and len(X_test) > 0

    # Reuse the active training run or start a standalone registration run
    run_context = (
        nullcontext(run) if run is not None
        else _start_mlflow_run("Model_Registration")
    )

    with run_context as run:
        client = MlflowClient()

        # Candidate
        candidate_metrics = _score(model, X_test, y_test) if has_test else {}
        mlflow.log_metrics(candidate_metrics)
        candidate_score = candidate_metrics.get(metric_name)
        if has_test:
            mlflow.log_metric("test_rows", len(X_test))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            serialization_format="cloudpickle",
            registered_model_name=model_name,
            input_example=input_example,
        )
        # Find the model version registered by this run
        run_id = run.info.run_id
        versions = client.search_model_versions(
            filter_string=f"name = '{model_name}' AND run_id = '{run_id}'"
        )
        # Ensure exactly one model version is associated with this run
        if len(versions) != 1:
            raise ValueError(
                f"Expected one version of {model_name} for run {run_id}, "
                f"found {len(versions)}."
            )

        version_str = str(versions[0].version)

        # Evaluate the current champion on the same data
        if candidate_score is None or not isfinite(candidate_score):
            raise ValueError(f"Invalid candidate score for {metric_name}")

        registered_model = client.get_registered_model(model_name)
        champion_version = registered_model.aliases.get(alias)
        champion_score = None

        if champion_version is not None:
            champion_version = str(champion_version)
            champion_uri = f"models:/{model_name}/{champion_version}"
            champ_model = mlflow.sklearn.load_model(champion_uri)

            champion_score = _score(
                champ_model, X_test, y_test
            ).get(metric_name)

            if champion_score is None or not isfinite(champion_score):
                raise ValueError(f"Invalid champion score for {metric_name}")

            mlflow.log_metric("champion_score_same_test", champion_score)

        # Decision
        if force_promote:
            promoted, reason = True, "forced"
        elif champion_version is None:
            promoted, reason = True, "no champion yet"
        elif candidate_score > champion_score + min_delta:
            promoted, reason = True, f"{metric_name} {candidate_score:.4f} > {champion_score:.4f} + {min_delta}"
        else:
            promoted, reason = False, f"{metric_name} {candidate_score:.4f} <= {champion_score:.4f} + {min_delta}"

        if promoted:
            client.set_registered_model_alias(model_name, alias, version_str)
        mlflow.set_tags({"promoted": str(promoted), "promotion_reason": reason,
                         "compared_to_version": str(champion_version)})

        return {
            "mlflow_registered": True,
            "run_id": run.info.run_id,
            "model_name": model_name,
            "version": version_str,
            "alias": alias,
            "promoted": promoted,
            "reason": reason,
            "metric": metric_name,
            "candidate_metric": candidate_score,
            "champion_metric_same_test": champion_score,
            "champion_version": champion_version,
            "test_rows": len(X_test) if has_test else 0,
        }


def run_training(
    n_estimators: int = XGBOOST_PARAMS_DEFAULT["n_estimators"],
    max_depth: Optional[int] = XGBOOST_PARAMS_DEFAULT["max_depth"],
    gap_days: int = TEMPORAL_GAP_DAYS_DEFAULT,
) -> Dict[str, Any]:
    """Run the complete training pipeline with MLflow tracking."""

    with _start_mlflow_run("Model_Training") as run:

        # Load historical weather observations
        df = load_db()

        # Prepare training and validation data
        X_train, y_train, X_val, y_val = prepare_training_data(df, gap_days=gap_days)

        # Log training and validation datasets
        _log_dataset(X_train, y_train, context="training")
        _log_dataset(X_val, y_val, context="validation")

        # Train model
        model = train_model(X_train, y_train, n_estimators, max_depth)

        # Save model locally
        model_path = save_model(model)

        # Register model and compare with champion
        promotion = register_and_maybe_promote_champion(
            model,
            X_val,
            y_val,
            run=run,
            input_example=X_train.head(5).astype(float),
        )

    return {
        "status": "ok",
        "model_path": str(model_path),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "train_rows": len(X_train),
        "test_rows": len(X_val),
        "mlflow": promotion,
    }


def make_train_val_split(
    df,
    train_ratio=0.8,
    gap_days=TEMPORAL_GAP_DAYS_DEFAULT
):
    """Split observations chronologically with a configurable time gap."""

    # Validate inputs
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if gap_days < 0:
        raise ValueError("gap_days must not be negative.")

    if df.empty:
        raise ValueError("Dataset must not be empty.")

    # Sort data chronologically
    df = df.sort_values("Date")

    # Determine split date
    split_idx = int(len(df) * train_ratio)
    split_date = df.iloc[split_idx]["Date"]

    # Exclude observations whose target falls into the validation period
    gap = pd.Timedelta(days=gap_days)

    train = df[df["Date"] < split_date - gap]
    val = df[df["Date"] >= split_date]

    # Validate split
    if train.empty or val.empty:
        raise ValueError("Training and validation sets must not be empty.")

    return train, val


def prepare_training_data(
    df,
    train_ratio=0.8,
    gap_days=TEMPORAL_GAP_DAYS_DEFAULT
):
    """Prepare weather observations for training and validation."""

    # Remove missing targets
    df = df.dropna(subset=["RainTomorrow"]).copy()

    # Convert dates for chronological splitting
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")

    # Validate target values
    if not df["RainTomorrow"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected RainTomorrow label.")

    # Split data before preprocessing to prevent data leakage
    train, val = make_train_val_split(
        df,
        train_ratio=train_ratio,
        gap_days=gap_days
    )

    # Preprocess training and validation data independently
    train = preprocess_data(train)
    val = preprocess_data(val)

    # Convert targets to integers
    train["RainTomorrow"] = train["RainTomorrow"].astype(int)
    val["RainTomorrow"] = val["RainTomorrow"].astype(int)

    # Log split metadata
    if mlflow.active_run() is not None:
        _log_split_metadata(train, val, train_ratio, gap_days)

    # Separate features and target
    X_train = train.drop(columns=["RainTomorrow", "Date"])
    y_train = train["RainTomorrow"]

    X_val = val.drop(columns=["RainTomorrow", "Date"])
    y_val = val["RainTomorrow"]

    return X_train, y_train, X_val, y_val


def train_model(
    X_train,
    y_train,
    n_estimators=XGBOOST_PARAMS_DEFAULT["n_estimators"],
    max_depth=XGBOOST_PARAMS_DEFAULT["max_depth"],
):
    """Train an XGBoost classifier with configurable hyperparameters."""

    # Merge default and custom hyperparameters
    hyperparams = XGBOOST_PARAMS_DEFAULT | {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
    }

    # Log hyperparameters if an MLflow run is active
    if mlflow.active_run() is not None:
        mlflow.log_params(hyperparams)

    model = XGBClassifier(**hyperparams)
    model.fit(X_train, y_train)

    return model


def save_model(model):
    PATH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = PATH_MODEL_DIR / f"model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    return model_path


if __name__ == "__main__":
    results = run_training(n_estimators=200, max_depth=3)

    print("Saved:", results["model_path"])
    print("MLflow:", results["mlflow"])
    