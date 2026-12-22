"""Train & Predict weather API"""

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.data.make_dataset import append_data
from src.features.build_features import load_db, preprocess_data
from src.models.predict_model import load_champion, predict_weather, probability_weather
from src.models.train_model import training_pipeline
from src.models.model_selection import get_champion


api = FastAPI(
    title="Train & Predict weather API",
    description="API for training an new model and predict the weather based on your inputs.",
    version="1.0.0"
)

@api.get('/health', summary="Check API availability", tags=["Health"])
def check_health():
    """Checks whether the API is functional."""
    return {"status": "ok"}

class WeatherFeatures(BaseModel):
    Date: str
    Location: str
    MinTemp: float | None
    MaxTemp: float | None
    Rainfall: float | None
    Evaporation: float | None
    Sunshine: float | None
    WindGustDir: str | None
    WindGustSpeed: float | None
    WindDir9am: str | None
    WindDir3pm: str | None
    WindSpeed9am: float | None
    WindSpeed3pm: float | None
    Humidity9am: float | None
    Humidity3pm: float | None
    Pressure9am: float | None
    Pressure3pm: float | None
    Cloud9am: float | None
    Cloud3pm: float | None
    Temp9am: float | None
    Temp3pm: float | None
    RainToday: str | None

class WeatherPrediction(BaseModel):
    RainTomorrow: bool
    Probability: float


@api.post('/predict', summary="Predict if it is raining tomorrow", tags=["Prediction"], response_model=WeatherPrediction, responses={
        503: {"description": "No champion model available"}
    })
def predict(features: WeatherFeatures):
    """Predict whether it will rain tomorrow at a given location in Australia.

    The prediction is generated using the current **champion model**
    from the MLflow Model Registry.

    Provide the weather observations for the reference date.
    Missing meteorological measurements can be submitted as `null`.

    **Response**

    - `RainTomorrow`: Predicted occurrence of rainfall on the following day.
    - `Probability`: Estimated probability of rainfall between 0 and 1.

    Rainfall is defined as at least 1 mm of precipitation.
    """

    # Convert to dataframe
    features_df = pd.DataFrame([features.model_dump()])

    # Preprocess data
    features_df_pp = preprocess_data(features_df)

    if get_champion() is None:
        raise HTTPException(
            status_code=503,
            detail="No champion model available."
        )

    model = load_champion()

    # Align features with training data
    features_df_pp = features_df_pp.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Ensure numeric data types, as columns containing only None may have object dtype
    features_df_pp = features_df_pp.astype(float)

    # Generate predictions
    y_pred = predict_weather(model, features_df_pp)
    y_prob = probability_weather(model, features_df_pp)

    # Return result
    return WeatherPrediction(
        RainTomorrow=bool(y_pred[0]),
        Probability=float(y_prob[0])
    )


@api.post('/training', summary="Train a new prediction model based on new and historical data", tags=["Training"])
def training(file: UploadFile = File(...),
    n_estimators: int | None = Form(None, ge=1),
    max_depth: int | None = Form(None, ge=1),
    learning_rate: float | None = Form(None, gt=0, le=1),
    train_val_ratio: float | None = Form(None, gt=0, lt=1)
):
    """Train a new model using historical and newly uploaded weather data.

    Upload a CSV file following the WeatherAUS dataset structure.
    New observations are added to the database. Duplicate observations
    are identified by their combination of date and location.

    **Training process**

    1. Store new weather observations.
    2. Perform a chronological training and validation split.
    3. Train and register a new XGBoost model in MLflow.
    4. Evaluate the challenger and the current champion on the same
       validation dataset.
    5. Promote the challenger if it achieves a higher F1-score.

    If no champion exists, the first successfully evaluated model
    becomes the champion.

    **Optional parameters**

    Unspecified hyperparameters and split ratios are replaced with
    the configured default values.

    **Response**

    - `run_id`: MLflow training run identifier.
    - `challenger_version`: Version of the newly trained model.
    - `champion_version`: Champion version after model selection.
    - `promoted`: Whether the challenger became the new champion.
    """
    
    # Collect hyperparameters and remove None values
    hyperparams = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate
    }
    hyperparams = {
    k: v for k, v in hyperparams.items() if v is not None
    }
    
    # Read uploaded CSV file
    df_new = pd.read_csv(file.file)
    print(f"csv file {file.filename} loaded.", flush=True)

    # Store new data into db
    append_data(df_new)

    # MLFlow with champion-challenger
    df = load_db()
    results_dict = training_pipeline(df, train_val_ratio, hyperparams)

    return results_dict
