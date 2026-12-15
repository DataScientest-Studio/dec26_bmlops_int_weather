from fastapi import FastAPI, Query, HTTPException, Response, Header, Body
import pandas as pd
from pydantic import BaseModel

import src.features.build_features
import src.models.predict
import src.models.training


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

@api.post('/predict', summary="Predict if it is tomorrow raining", tags=["Prediction"], response_model=WeatherPrediction)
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


""" @api.post(
    '/training',
    summary="Create a new question",
    tags=["Administration"],
    status_code=201,
    responses={
        201: {"description": "Question successfully created"},
        401: {"description": "Invalid or missing credentials"},
        403: {"description": "Admin privileges required"}
    }
)
def create_question(
    question: Question = Body(
        ...,
        description="New multiple-choice question to be added to the database"
    ),
    authorization: str | None = Header(
        None,
        description="Administrator credentials in the format Basic username:password"
    )
):
    Creates a new question and saves it to the database.
    Only authenticated users with administrator privileges
    are allowed to create new questions.
    
    #Authenticate user
    username = authenticate(authorization)

    #Check admin privileges
    if username != "admin":
        raise HTTPException(
            status_code=403,
            detail="Admin privileges required"
        )
    
    db = load_db()
    new_question = pd.DataFrame([question.model_dump()])
    db = pd.concat([db, new_question], ignore_index=True)
    db.to_excel(para.path_excel, index=False)

    return {"message": "Question successfully created"} """