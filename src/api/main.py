from datetime import date as Date
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import FastAPI, File, HTTPException, UploadFile
import pandas as pd
from pydantic import BaseModel, Field

from src.api.monitoring_routes import router as monitoring_router
from src.config import XGBOOST_PARAMS_DEFAULT
from src.data.daily_batches import fetch_open_meteo_recent_batch, ingest_batch_df, simulate_next_day_batch
from src.data.make_dataset import append_data
from src.features.build_features import WEATHER_COLUMNS
from src.models.predict_model import (
    ChampionUnavailableError,
    load_champion,
    predict_rain,
)
from src.models.train_model import run_training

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


def normalize_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        col: WEATHER_COLUMNS[col.strip().lower()]
        for col in df.columns
        if col.strip().lower() in WEATHER_COLUMNS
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
    """Hyperparameters for training a new XGBoost model."""

    n_estimators: int = Field(
        default=XGBOOST_PARAMS_DEFAULT["n_estimators"],
        ge=10,
        le=1000,
        description="Number of boosting rounds"
    )

    max_depth: int = Field(
        default=XGBOOST_PARAMS_DEFAULT["max_depth"],
        ge=2,
        le=100,
        description="Maximum tree depth"
    )


class WeatherObservation(BaseModel):
    date: Date
    location: str = Field(..., min_length=1)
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
        _, model_source = load_champion(force_reload=False)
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


@app.post("/training/", tags=["Training"])
def trigger_training(payload: Optional[TrainingRequest] = None) -> Dict[str, Any]:
    params = payload or TrainingRequest()
    try:
        result = run_training(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
        )
        _, model_source = load_champion(force_reload=True)
        result["active_model_source"] = model_source
        return result

    except ChampionUnavailableError as exc:
        logger.exception("Champion loading failed")
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc
    
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


@app.post(
    "/training/upload",
    summary="Append CSV data and train a new model",
    tags=["Training"]
)
def training_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Append new weather observations and trigger the training pipeline."""

    try:
        # Read and normalize uploaded CSV
        df_new = pd.read_csv(file.file)
        df_new = normalize_weather_df(df_new)

        # Append new observations to database
        append_data(df_new)

        # Run training pipeline
        result = run_training()

        # Reload active champion
        _, model_source = load_champion(force_reload=True)

        # Extend training results with upload information
        result["filename"] = file.filename
        result["active_model_source"] = model_source
        result["message"] = "Model successfully trained."

        return result

    except HTTPException:
        raise

    except ChampionUnavailableError as exc:
        logger.exception("Champion loading failed")
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Upload training failed: {exc}"
        ) from exc
    

@app.post("/predict/", tags=["Prediction"])
def predict(payload: PredictRequest) -> Dict[str, Any]:
    try:
        records = (
            [item.model_dump() for item in payload.records]
            if isinstance(payload.records, list)
            else payload.records.model_dump()
        )

        # Generate predictions
        output = predict_rain(
            records=records,
            return_probabilities=payload.return_probabilities
        )

        # Extract model version for monitoring
        output["model_version"] = _model_version(
            output["active_model_source"]
        )

        return output

    except ChampionUnavailableError as exc:
        logger.exception("Champion loading failed")
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}"
        ) from exc


@app.post("/model/reload", tags=["Model"])
def reload_model() -> Dict[str, Any]:
    try:
        _, model_source = load_champion(force_reload=True)

        return {
            "status": "reloaded",
            "active_model_source": model_source
        }

    except ChampionUnavailableError as exc:
        logger.exception("Champion reload failed")
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc
    