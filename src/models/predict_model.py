"Predict weather from a trained model."

import joblib
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss
)

from src.config import PATH_MODEL_DIR
from src.features.build_features import WEATHER_COLUMNS, preprocess_data

_CACHED_MODEL: Optional[Any] = None
_CACHED_SOURCE: Optional[str] = None
_MODEL_CACHE_LOCK = threading.Lock()


def grab_latest_model():
    latest_model_path = max(PATH_MODEL_DIR.glob("model_*.pkl"), default=None)
    return latest_model_path


def load_model(model_path: Path):
    return joblib.load(model_path)


def predict_weather(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred


def probability_weather(model, X_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    return y_prob


def show_metrics(model, X_test, y_test):
    y_pred = predict_weather(model, X_test)
    y_prob = probability_weather(model, X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "average_precision": average_precision_score(y_test, y_prob),
        "log_loss": log_loss(y_test, y_prob)
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


def _try_load_mlflow_champion() -> Optional[Tuple[Any, str]]:
    """Load the current champion model from the MLflow Model Registry."""
    model_name = os.getenv("MLFLOW_MODEL_NAME", "weather_aus_rain_classifier")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
    client = mlflow.MlflowClient()

    # Determine current champion version
    version = client.get_model_version_by_alias(model_name, alias)

    # Load the specific champion version as a native XGBoost classifier
    model_uri = f"models:/{model_name}/{version.version}"
    model = mlflow.sklearn.load_model(model_uri)

    return model, f"mlflow:{model_name}@{alias} (v{version.version})"


def load_champion_or_local_model(force_reload: bool = False) -> Tuple[Any, str]:
    """Return cached (model, source), preferring MLflow @champion and falling back to local."""
    global _CACHED_MODEL, _CACHED_SOURCE

    with _MODEL_CACHE_LOCK:
        if not force_reload and _CACHED_MODEL is not None and _CACHED_SOURCE is not None:
            return _CACHED_MODEL, _CACHED_SOURCE

        try:
            mlflow_loaded = _try_load_mlflow_champion()
            if mlflow_loaded is not None:
                _CACHED_MODEL, _CACHED_SOURCE = mlflow_loaded
                return _CACHED_MODEL, _CACHED_SOURCE
        except Exception:
            # Fall back cleanly to local artifacts when MLflow/registry is offline or unseeded.
            pass

        model_path = grab_latest_model()
        if model_path is None:
            baseline = PATH_MODEL_DIR / "baseline_rf.joblib"
            if baseline.exists():
                model_path = baseline
            else:
                raise FileNotFoundError(
                    f"No MLflow @champion model available and no local model found in {PATH_MODEL_DIR}"
                )
        model = load_model(model_path)
        _CACHED_MODEL = model
        _CACHED_SOURCE = f"local:{model_path}"
        return _CACHED_MODEL, _CACHED_SOURCE


def predict_rain(
    records: Union[Dict[str, Any], List[Dict[str, Any]]],
    return_probabilities: bool = True,
) -> Dict[str, Any]:
    """Predict next-day rain for one or more weather observations."""

    # Load model
    model, source = load_champion_or_local_model(force_reload=False)

    # Convert single or multiple observations to DataFrame
    rows = records if isinstance(records, list) else [records]
    raw = pd.DataFrame(rows).rename(columns=WEATHER_COLUMNS)

    # Ensure all input columns are present
    inputs = [col for col in WEATHER_COLUMNS.values() if col != "RainTomorrow"]

    # Preprocess data
    features = preprocess_data(raw.reindex(columns=inputs))

    # Align features with training data and preserve missing values
    X = features.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    ).astype(float)

    # Generate predictions
    predictions = predict_weather(model, X)

    result = {
        "active_model_source": source,
        "predictions": predictions.astype(bool).tolist(),
        "count": len(rows),
    }

    # Optionally include probabilities
    if return_probabilities:
        result["probabilities"] = probability_weather(model, X).tolist()

    return result


if __name__ == "__main__":
    from src.models.train_model import make_train_test_split


    X_train, y_train, X_test, y_test = make_train_test_split()
    show_metrics(X_test, y_test)
