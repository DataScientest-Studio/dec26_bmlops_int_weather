from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict_model import load_champion_or_local_model, predict_rain
from src.models.train_model import run_training

app = FastAPI(
    title="Rain in Australia MLOps API",
    description="End-to-end training, MLflow @champion promotion, and rain prediction service.",
    version="0.2.0",
)


class TrainingRequest(BaseModel):
    n_estimators: int = Field(default=100, ge=10, le=1000, description="Number of trees in RandomForest")
    max_depth: Optional[int] = Field(default=12, ge=2, le=100, description="Maximum tree depth (None for unlimited)")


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


@app.get("/health")
def health_check() -> Dict[str, Any]:
    _, model_source = load_champion_or_local_model(force_reload=False)
    return {
        "status": "ok",
        "active_model_source": model_source,
    }


@app.post("/training/")
def trigger_training(payload: Optional[TrainingRequest] = None) -> Dict[str, Any]:
    params = payload or TrainingRequest()
    try:
        result = run_training(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
        )
        # Refresh in-memory model cache so /predict/ immediately uses any newly promoted @champion
        _, model_source = load_champion_or_local_model(force_reload=True)
        result["active_model_source"] = model_source
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


@app.post("/predict/")
def predict(payload: PredictRequest) -> Dict[str, Any]:
    try:
        _, model_source = load_champion_or_local_model(force_reload=False)
        if isinstance(payload.records, list):
            records = [item.model_dump() for item in payload.records]
        else:
            records = payload.records.model_dump()

        output = predict_rain(
            records=records,
            return_probabilities=payload.return_probabilities,
        )

        if isinstance(output, dict):
            return {
                "active_model_source": model_source,
                **output,
            }

        return {
            "active_model_source": model_source,
            "predictions": output,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

@app.get("/")
def root():
    return {"message": "WeatherAUS Rain Prediction API is running", "docs": "/docs"}