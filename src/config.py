""""Configuration metadata"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"
NAME_DB = "weather"
PATH_MODEL_DIR = PROJECT_ROOT / "models"

# Machine Learning
EXPERIMENT_NAME = "WeatherForecasting"
XGBOOST_PARAMS_DEFAULT = {
    "n_estimators" : 300,
    "max_depth" : 5,
    "learning_rate" : 0.05,
    "random_state": 42,
    "n_jobs": -1
}
TRAIN_VAL_RATIO_DEFAULT = 0.8

# MLFlow
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "RainTomorrowClassifier"
MODEL_SELECTION_METRIC = "f1_score"
