"""Train & Predict weather API"""

import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel

from src.data.make_dataset import append_data
from src.features.build_features import preprocess_data
from src.models.predict_model import grab_latest_model, load_model, predict_weather, probability_weather
from src.models.train_model import make_train_test_split, train_model, save_model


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
    features_df_pp = preprocess_data(features_df)

    # Load trained model and call predict and probability functions
    latest_model_path = grab_latest_model()
    model = load_model(latest_model_path)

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
    learning_rate: float | None = Form(None, gt=0, le=1)
):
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

    # Prepare training and test data
    X_train, y_train, _, _ = make_train_test_split()

    # Train a new model
    model = train_model(X_train, y_train, hyperparams)

    # Save the new model
    model_path = save_model(model)

    return {"message": "Model successfully trained."}
