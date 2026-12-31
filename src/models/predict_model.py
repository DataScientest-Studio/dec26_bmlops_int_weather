"""Predict weather from a trained model."""

import os
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import mlflow
import pandas as pd

from src.features.build_features import WEATHER_COLUMNS, preprocess_data


_CACHED_MODEL: Optional[Any] = None
_CACHED_SOURCE: Optional[str] = None
_MODEL_CACHE_LOCK = threading.Lock()


def _load_mlflow_champion() -> Tuple[Any, str]:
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


class ChampionUnavailableError(RuntimeError):
    """The champion could not be loaded from MLflow."""


def load_champion(force_reload: bool = False) -> Tuple[Any, str]:
    """Return the cached champion or load it from MLflow."""
    global _CACHED_MODEL, _CACHED_SOURCE

    with _MODEL_CACHE_LOCK:

        # Return cached champion if available
        if not force_reload and _CACHED_MODEL is not None and _CACHED_SOURCE is not None:
            return _CACHED_MODEL, _CACHED_SOURCE

        # Load champion from MLflow
        try:
            model, source = _load_mlflow_champion()
        except Exception as exc:
            raise ChampionUnavailableError(
                "Could not load the MLflow champion."
            ) from exc

        # Update cache only after successful loading
        _CACHED_MODEL, _CACHED_SOURCE = model, source

        return model, source


def predict_rain(
    records: Union[Dict[str, Any], List[Dict[str, Any]]],
    return_probabilities: bool = True,
) -> Dict[str, Any]:
    """Predict next-day rain for one or more weather observations."""

    # Load champion model and its source
    model, source = load_champion(force_reload=False)

    # Convert single or multiple observations to DataFrame
    rows = records if isinstance(records, list) else [records]
    raw_df = pd.DataFrame(rows).rename(columns=WEATHER_COLUMNS)

    # Ensure all input columns exist
    input_columns = [
        col for col in WEATHER_COLUMNS.values()
        if col != "RainTomorrow"
    ]
    raw_df = raw_df.reindex(columns=input_columns)

    # Preprocess input data
    features_df = preprocess_data(raw_df)

    # Align features with training data
    X = features_df.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    ).astype(float)

    # Generate predictions
    predictions = model.predict(X)

    result = {
        "active_model_source": source,
        "predictions": predictions.astype(bool).tolist(),
        "count": len(rows),
    }

    # Optionally include probabilities
    if return_probabilities:
        result["probabilities"] = model.predict_proba(X)[:, 1].tolist()

    return result
