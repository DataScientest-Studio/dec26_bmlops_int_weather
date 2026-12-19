""""Configuration metadata"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"
NAME_DB = "weather"
PATH_MODEL_DIR = PROJECT_ROOT / "models"

EXPERIMENT_NAME = "WeatherForecasting"
