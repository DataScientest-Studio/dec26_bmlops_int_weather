import os
from typing import Optional
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

MODEL_PATH = os.getenv("MODEL_PATH", "models/baseline_rf.joblib")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "weather_aus_rain_classifier")
CHAMPION_ALIAS = os.getenv("CHAMPION_ALIAS", "champion")

_CACHED_MODEL = None
_CACHED_SOURCE: Optional[str] = None


def load_champion_or_local_model(force_reload: bool = False):
    global _CACHED_MODEL, _CACHED_SOURCE

    if _CACHED_MODEL is not None and not force_reload:
        return _CACHED_MODEL, _CACHED_SOURCE

    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        model = mlflow.sklearn.load_model(model_uri)
        _CACHED_MODEL = model
        _CACHED_SOURCE = model_uri
        return _CACHED_MODEL, _CACHED_SOURCE
    except Exception as exc:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            _CACHED_MODEL = model
            _CACHED_SOURCE = f"local:{MODEL_PATH}"
            return _CACHED_MODEL, _CACHED_SOURCE
        raise RuntimeError(
            f"Failed to load MLflow model '{model_uri}' ({exc}) and local fallback '{MODEL_PATH}' was not found."
        ) from exc


import numpy as np
import pandas as pd

NUM_COLS = [
    "mintemp", "maxtemp", "rainfall", "evaporation", "sunshine",
    "windgustspeed", "windspeed9am", "windspeed3pm", "humidity9am",
    "humidity3pm", "pressure9am", "pressure3pm", "cloud9am", "cloud3pm",
    "temp9am", "temp3pm",
]
CAT_COLS = ["location", "windgustdir", "winddir9am", "winddir3pm", "raintoday"]
EXPECTED_COLS = NUM_COLS + CAT_COLS


def _build_input_df(records) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, dict):
        df = pd.DataFrame([records])
    else:
        df = pd.DataFrame(records)

    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = np.nan

    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = pd.Series([np.nan] * len(df), index=df.index, dtype="object")
        else:
            df[col] = df[col].astype("object")

    return df[EXPECTED_COLS]


def predict_rain(records, return_probabilities: bool = False):
    model, _ = load_champion_or_local_model()
    df = _build_input_df(records)

    preds = model.predict(df)
    if return_probabilities and hasattr(model, "predict_proba"):
        probs = model.predict_proba(df)[:, 1]
        return {
            "predictions": preds.tolist(),
            "rain_probabilities": [round(float(p), 4) for p in probs],
        }

    return preds.tolist()