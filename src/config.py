"""Configuration metadata. Paths can be overridden with environment variables (tests, Docker)."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR

# Project paths
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = Path(os.getenv("WEATHER_DATA_DIR", str(BASE_DIR / "data")))
NAME_DB = "weather"
PATH_MODEL_DIR = Path(os.getenv("WEATHER_MODEL_DIR", str(PROJECT_ROOT / "models")))

# MLflow (tracking DB, artifact folder, registered model) - one place for all modules
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "weather_aus_rain_classifier")
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", str(PROJECT_ROOT / "mlruns"))

# XGBoost default hyperparameters
XGBOOST_PARAMS_DEFAULT = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "random_state": 42,
    "n_jobs": -1,
}

# Forecast horizon in calendar days
TEMPORAL_GAP_DAYS_DEFAULT = 1
