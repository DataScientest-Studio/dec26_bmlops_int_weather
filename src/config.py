""""Configuration metadata"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = BASE_DIR / "data"
NAME_DB = "weather"
PATH_MODEL_DIR = PROJECT_ROOT / "models"
