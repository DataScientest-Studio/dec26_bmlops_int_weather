import logging
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.data.make_dataset import append_data
from src.features.build_features import preprocess_data
from src.models.predict_model import (
    grab_latest_model,
    load_champion_or_local_model,
    load_model,
    predict_rain,
    predict_weather,
    probability_weather,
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


class WeatherObservation(BaseModel):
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


class WeatherFeaturesLegacy(BaseModel):
    Date: str
    Location: str
    MinTemp: Optional[float] = None
    MaxTemp: Optional[float] = None
    Rainfall: Optional[float] = None
    Evaporation: Optional[float] = None
    Sunshine: Optional[float] = None
    WindGustDir: Optional[str] = None
    WindGustSpeed: Optional[float] = None
    WindDir9am: Optional[str] = None
    WindDir3pm: Optional[str] = None
    WindSpeed9am: Optional[float] = None
    WindSpeed3pm: Optional[float] = None
    Humidity9am: Optional[float] = None
    Humidity3pm: Optional[float] = None
    Pressure9am: Optional[float] = None
    Pressure3pm: Optional[float] = None
    Cloud9am: Optional[float] = None
    Cloud3pm: Optional[float] = None
    Temp9am: Optional[float] = None
    Temp3pm: Optional[float] = None
    RainToday: Optional[str] = None


class WeatherPredictionLegacy(BaseModel):
    RainTomorrow: bool
    Probability: float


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

        return {
            "message": "Model successfully trained.",
            "filename": file.filename,
            "model_path": str(model_path),
            "mlflow": promotion,
            "active_model_source": model_source,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload training failed: {exc}")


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
        if isinstance(output, dict):
            return {"active_model_source": model_source, **output}
        return {"active_model_source": model_source, "predictions": output}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post(
    "/predict/legacy",
    summary="Predict using legacy PascalCase schema and latest local model",
    tags=["Prediction"],
    response_model=WeatherPredictionLegacy,
)
def predict_legacy(features: WeatherFeaturesLegacy) -> WeatherPredictionLegacy:
    try:
        features_df = pd.DataFrame([features.model_dump()])
        features_df_pp = preprocess_data(features_df)
        latest_model_path = grab_latest_model()
        model = load_model(latest_model_path)

        features_df_pp = features_df_pp.reindex(columns=model.feature_names_in_, fill_value=0).astype(float)
        y_pred = predict_weather(model, features_df_pp)
        y_prob = probability_weather(model, features_df_pp)
        return WeatherPredictionLegacy(RainTomorrow=bool(y_pred[0]), Probability=float(y_prob[0]))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Legacy prediction failed: {exc}")

@app.post("/model/reload", tags=["Model"])
def reload_model() -> Dict[str, Any]:
    _, model_source = load_champion_or_local_model(force_reload=True)
    return {"status": "reloaded", "active_model_source": model_source}