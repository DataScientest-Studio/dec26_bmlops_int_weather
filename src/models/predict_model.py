"Predict weather from a trained model."

from pathlib import Path

import joblib
import os
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
import mlflow
import pandas as pd
import numpy as np
from src.features.build_features import preprocess_data

_MODEL_CACHE_LOCK = threading.Lock()
_CACHED_MODEL: Optional[Any] = None
_CACHED_SOURCE: Optional[str] = None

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
    """Attempt to load MLflow model alias @champion if configured and reachable."""
    model_name = os.getenv("MLFLOW_MODEL_NAME", "weather_aus_rain_classifier")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
    model_uri = f"models:/{model_name}@{alias}"
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(model_name, alias)
    model = mlflow.pyfunc.load_model(model_uri)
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
    """Run predictions using the active champion or local model."""
    model, model_source = load_champion_or_local_model(force_reload=False)
    rows = records if isinstance(records, list) else [records]
    raw_df = pd.DataFrame(rows)

    estimator = getattr(model, "_model_impl", None)
    sklearn_model = getattr(estimator, "sklearn_model", model)
    is_sklearn_pipeline = hasattr(sklearn_model, "named_steps") and "prep" in sklearn_model.named_steps

    if is_sklearn_pipeline:
        feature_names = getattr(sklearn_model, "feature_names_in_", None)
        features_df = (
            raw_df.reindex(columns=feature_names) if feature_names is not None else raw_df
        )
    else:
        rename_map = {
            "date": "Date",
            "location": "Location",
            "mintemp": "MinTemp",
            "maxtemp": "MaxTemp",
            "rainfall": "Rainfall",
            "evaporation": "Evaporation",
            "sunshine": "Sunshine",
            "windgustdir": "WindGustDir",
            "windgustspeed": "WindGustSpeed",
            "winddir9am": "WindDir9am",
            "winddir3pm": "WindDir3pm",
            "windspeed9am": "WindSpeed9am",
            "windspeed3pm": "WindSpeed3pm",
            "humidity9am": "Humidity9am",
            "humidity3pm": "Humidity3pm",
            "pressure9am": "Pressure9am",
            "pressure3pm": "Pressure3pm",
            "cloud9am": "Cloud9am",
            "cloud3pm": "Cloud3pm",
            "temp9am": "Temp9am",
            "temp3pm": "Temp3pm",
            "raintoday": "RainToday",
            "raintomorrow": "RainTomorrow",
        }
        df_for_prep = raw_df.rename(columns=rename_map).copy()
        for col in ("Location", "WindGustDir", "WindDir9am", "WindDir3pm"):
            if col not in df_for_prep.columns:
                df_for_prep[col] = None
        features_df = preprocess_data(df_for_prep)
        feature_names = getattr(sklearn_model, "feature_names_in_", None)
        if feature_names is not None:
            features_df = features_df.reindex(columns=feature_names, fill_value=0)
        # Ensure numeric data types while preserving missing values for XGBoost
        features_df = features_df.apply(pd.to_numeric, errors="coerce")

    if hasattr(model, "predict_proba") and not hasattr(model, "unwrap_python_model"):
        preds = predict_weather(model, features_df)
        if return_probabilities:
            raw_probs = np.asarray(probability_weather(model, features_df))
            probs = raw_probs[:, 1] if raw_probs.ndim == 2 and raw_probs.shape[1] > 1 else np.atleast_1d(raw_probs)
        else:
            probs = None
    else:
        pyfunc_output = model.predict(features_df)
        probs = None

        if hasattr(pyfunc_output, "columns"):
            prob_cols = [c for c in pyfunc_output.columns if "prob" in str(c).lower()]
            if prob_cols:
                prob_arr = np.asarray(pyfunc_output[prob_cols[-1]])
                probs = prob_arr[:, 1] if prob_arr.ndim == 2 and prob_arr.shape[1] > 1 else np.atleast_1d(prob_arr)
            raw_preds = np.asarray(pyfunc_output.iloc[:, 0])
        else:
            raw_preds = np.asarray(pyfunc_output)
            if raw_preds.ndim == 2 and raw_preds.shape[1] > 1:
                probs = raw_preds[:, 1]
                raw_preds = probs >= 0.5

        preds = raw_preds

        if return_probabilities and probs is None:
            prob_estimator = sklearn_model
            if not hasattr(prob_estimator, "predict_proba") and hasattr(model, "unwrap_python_model"):
                unwrapped = model.unwrap_python_model()
                for attr in ("sklearn_model", "model", "estimator", "_model"):
                    candidate = getattr(unwrapped, attr, None)
                    if candidate is not None and hasattr(candidate, "predict_proba"):
                        prob_estimator = candidate
                        break

            if hasattr(prob_estimator, "predict_proba"):
                est_features = getattr(prob_estimator, "feature_names_in_", None)
                X_prob = (
                    features_df.reindex(columns=est_features, fill_value=0)
                    if est_features is not None
                    else features_df
                )
                raw_probs = np.asarray(prob_estimator.predict_proba(X_prob))
                probs = (
                    raw_probs[:, 1]
                    if raw_probs.ndim == 2 and raw_probs.shape[1] > 1
                    else np.atleast_1d(raw_probs)
                )

    payload: Dict[str, Any] = {
        "predictions": [bool(p) for p in preds],
        "count": len(rows),
    }
    if return_probabilities and probs is not None:
        payload["probabilities"] = [float(p) for p in probs]
    return payload

if __name__ == "__main__":
    from src.models.train_model import make_train_test_split
    from src.config import MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME

    # Load evaluation data
    _, _, X_test, y_test = make_train_test_split()

    # Load champion model from MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MLFLOW_MODEL_NAME}@champion"
    model = mlflow.sklearn.load_model(model_uri)

    # Align features with training data
    X_test = X_test.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Evaluate champion
    show_metrics(model, X_test, y_test)
