import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional, Union

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.api.monitoring_routes import router as monitoring_router
from src.monitoring.prediction_log import log_predictions
from src.monitoring.retrain_policy import record_training_event
from src.data.daily_batches import fetch_open_meteo_recent_batch, ingest_batch_df, simulate_next_day_batch
from src.data.make_dataset import append_data
from src.models.predict_model import (
    load_champion_or_local_model,
    predict_rain,
)
from src.models.train_model import (
    make_train_test_split,
    run_training,
    save_model,
    train_model,
    register_and_maybe_promote_champion,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Rain in Australia MLOps API",
    description="End-to-end training, MLflow @champion promotion, and rain prediction service.",
    version="1.0.0",
)
app.include_router(monitoring_router)


def _model_version(model_source: Optional[str]) -> Optional[str]:
    """'mlflow:name@champion (v3)' -> '3'; None for local fallback models."""
    match = re.search(r"\(v(\d+)\)", model_source or "")
    return match.group(1) if match else None

CANONICAL_WEATHER_COLUMNS = {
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

def normalize_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        col: CANONICAL_WEATHER_COLUMNS[col.strip().lower()]
        for col in df.columns
        if col.strip().lower() in CANONICAL_WEATHER_COLUMNS
    }
    normalized = df.rename(columns=rename_map)
    missing = [c for c in ("Date", "Location") if c not in normalized.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded CSV is missing required columns: {missing}",
        )
    normalized["Date"] = pd.to_datetime(normalized["Date"]).dt.strftime("%Y-%m-%d")
    return normalized

class TrainingRequest(BaseModel):
    n_estimators: int = Field(default=300, ge=10, le=1000, description="Number of boosting rounds")
    max_depth: Optional[int] = Field(default=5, ge=2, le=100, description="Maximum tree depth (None for unlimited)")
    trigger: Optional[str] = Field(default="manual", max_length=100, description="Why this training runs (logged)")


class WeatherObservation(BaseModel):
    date: Optional[str] = Field(default=None, description="Observation date YYYY-MM-DD (needed for seasonal features and to match the outcome later)")
    location: Optional[str] = None
    mintemp: Optional[float] = None
    maxtemp: Optional[float] = None
    rainfall: Optional[float] = None
    evaporation: Optional[float] = None
    sunshine: Optional[float] = None
    windgustdir: Optional[str] = None
    windgustspeed: Optional[float] = None
    winddir9am: Optional[str] = None
    winddir3pm: Optional[str] = None
    windspeed9am: Optional[float] = None
    windspeed3pm: Optional[float] = None
    humidity9am: Optional[float] = None
    humidity3pm: Optional[float] = None
    pressure9am: Optional[float] = None
    pressure3pm: Optional[float] = None
    cloud9am: Optional[float] = None
    cloud3pm: Optional[float] = None
    temp9am: Optional[float] = None
    temp3pm: Optional[float] = None
    raintoday: Optional[str] = None


class PredictRequest(BaseModel):
    records: Union[WeatherObservation, List[WeatherObservation]]
    return_probabilities: bool = True


@app.get("/", tags=["Health"])
def root() -> Dict[str, str]:
    return {"message": "WeatherAUS Rain Prediction API is running", "docs": "/docs"}


@app.get("/health", summary="Check API availability", tags=["Health"])
def health_check() -> Dict[str, Any]:
    try:
        _, model_source = load_champion_or_local_model(force_reload=False)
        return {"status": "ok", "model_source": model_source}
    except Exception as exc:
        logger.warning("Health check degraded; model unavailable: %s", exc)
        return {"status": "degraded", "model_source": None}


class IngestRequest(BaseModel):
    source: Literal["simulation", "open_meteo"] = Field(
        default="simulation",
        description="simulation: next day(s) from the historical CSV; open_meteo: a recent day from the Open-Meteo API",
    )
    days: int = Field(default=1, ge=1, le=3650, description="Days to ingest (simulation only)")
    days_ago: int = Field(default=1, ge=1, le=30, description="Which recent day to fetch (open_meteo only)")


@app.post("/data/ingest", summary="Ingest new daily observations into the database", tags=["Data"])
def ingest_data(payload: Optional[IngestRequest] = None) -> Dict[str, Any]:
    params = payload or IngestRequest()
    try:
        if params.source == "open_meteo":
            df = fetch_open_meteo_recent_batch(days_ago=params.days_ago)
            return {"source": "open_meteo", "rows_fetched": len(df), "rows_inserted": ingest_batch_df(df)}
        return {"source": "simulation", **simulate_next_day_batch(days=params.days)}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


def _log_training_event(trigger: Optional[str], mlflow_info: Optional[Dict[str, Any]]) -> None:
    """Best-effort: the retraining rule measures time since the last training from this table."""
    try:
        info = mlflow_info or {}
        record_training_event(trigger, info.get("version"), info.get("promoted"))
    except Exception:
        logger.exception("Could not record the training event")


@app.post("/training/", tags=["Training"])
def trigger_training(payload: Optional[TrainingRequest] = None) -> Dict[str, Any]:
    params = payload or TrainingRequest()
    try:
        result = run_training(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
        )
        _, model_source = load_champion_or_local_model(force_reload=True)
        result["active_model_source"] = model_source
        _log_training_event(params.trigger, result.get("mlflow"))
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


@app.post("/training/upload", summary="Append CSV data and train a local model", tags=["Training"])
def training_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        df_new = pd.read_csv(file.file)
        df_new = normalize_weather_df(df_new)
        append_data(df_new)
        X_train, y_train, X_test, y_test = make_train_test_split()
        model = train_model(X_train, y_train)
        model_path = save_model(model)

        promotion = register_and_maybe_promote_champion(model, X_test, y_test)
        _, model_source = load_champion_or_local_model(force_reload=True)
        _log_training_event("upload", promotion)

        return {
            "message": "Model successfully trained.",
            "filename": file.filename,
            "model_path": str(model_path),
            "mlflow": promotion,
            "active_model_source": model_source,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload training failed: {exc}")


def _log_api_predictions(records: Any, output: Any, model_source: Optional[str]) -> None:
    """Best-effort prediction log: a logging problem must never break a prediction."""
    if os.getenv("PREDICTION_LOGGING", "on").lower() == "off" or not isinstance(output, dict):
        return
    try:
        rows = records if isinstance(records, list) else [records]
        probs = output.get("probabilities") or [None] * len(rows)
        log_predictions(
            obs_dates=[r.get("date") for r in rows],
            locations=[r.get("location") for r in rows],
            probabilities=list(probs),
            predictions=list(output["predictions"]),
            model_source=model_source,
            source="api",
        )
    except Exception:
        logger.exception("Could not write the prediction log")


@app.post("/predict/", tags=["Prediction"])
def predict(payload: PredictRequest) -> Dict[str, Any]:
    try:
        _, model_source = load_champion_or_local_model(force_reload=False)
        records = (
            [item.model_dump() for item in payload.records]
            if isinstance(payload.records, list)
            else payload.records.model_dump()
        )
        output = predict_rain(records=records, return_probabilities=payload.return_probabilities)
        _log_api_predictions(records, output, model_source)
        meta = {"active_model_source": model_source, "model_version": _model_version(model_source)}
        if isinstance(output, dict):
            return {**meta, **output}
        return {**meta, "predictions": output}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/model/reload", tags=["Model"])
def reload_model() -> Dict[str, Any]:
    _, model_source = load_champion_or_local_model(force_reload=True)
    return {"status": "reloaded", "active_model_source": model_source}