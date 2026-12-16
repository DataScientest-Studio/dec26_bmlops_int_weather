"""API for """

from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, File, UploadFile
import pandas as pd
from pydantic import BaseModel
import sqlite3

import src.features.build_features
import src.models.predict
import src.models.training

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"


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

@api.post('/predict', summary="Predict if it is raining tomorrow", tags=["Prediction"], response_model=WeatherPrediction)
def predict(features: WeatherFeatures):
    # Convert to dataframe
    features_df = pd.DataFrame([features.model_dump()])
    
    # Preprocess data
    features_df_pp = src.features.build_features.preprocess_data(features_df)

    # Load trained model and call predict and probability functions
    model = src.models.predict.load_model()

    # Align features with training data
    features_df_pp = features_df_pp.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Ensure numeric data types, as columns containing only None may have object dtype
    features_df_pp = features_df_pp.astype(float)

    # Generate predictions
    y_pred = src.models.predict.predict_weather(model, features_df_pp)
    y_prob = src.models.predict.probability_weather(model, features_df_pp)

    # Return result
    return WeatherPrediction(
        RainTomorrow=bool(y_pred[0]),
        Probability=float(y_prob[0])
    )

@api.post('/training', summary="Train a new prediction model based on new and historical data", tags=["Training"])
def training(file: UploadFile = File(...)):
    # Read uploaded CSV file
    df_new = pd.read_csv(file.file)
    print(f"csv file {file.filename} loaded.", flush=True)

    # Check for missing values in key columns
    if df_new[["Date", "Location"]].isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="Date and Location must not be missing."
        )

    # Store data into db
    with sqlite3.connect("weather.db") as conn:
        df_new.to_sql(
            "weather_observations",
            conn,
            if_exists="append",
            index=False
        )
    print(f"Data stored to databank.", flush=True)

    # Prepare training and test data
    X_train, y_train, X_test, y_test = src.models.training.make_train_test_split()

    # Train a new model
    model = src.models.training.train_model(X_train, y_train)

    # Save the new model
    model_path = src.models.training.save_model(model)

    return {"message": "Model successfully trained."}
