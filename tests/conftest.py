"""Shared fixtures. Everything (database, models, MLflow) lives in a temp folder, never in the real project."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Must be set BEFORE any `src` module is imported (src.config reads these at import time).
_TMP = Path(tempfile.mkdtemp(prefix="weather_tests_"))
os.environ["WEATHER_DATA_DIR"] = str(_TMP / "data")
os.environ["WEATHER_MODEL_DIR"] = str(_TMP / "models")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(_TMP / 'mlflow.db').as_posix()}"
os.environ["MLFLOW_ARTIFACT_ROOT"] = str(_TMP / "mlruns")
os.environ["MLFLOW_MODEL_NAME"] = "weather_test_model"

COLUMNS = [
    "Date", "Location", "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustDir", "WindGustSpeed", "WindDir9am", "WindDir3pm", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm", "Cloud9am", "Cloud3pm",
    "Temp9am", "Temp3pm", "RainToday", "RainTomorrow",
]


def make_weather_df(days: int = 240, start: str = "2020-01-01", seed: int = 0) -> pd.DataFrame:
    """Small synthetic dataset in the same format as weatherAUS.csv (rain depends on humidity/pressure)."""
    rng = np.random.default_rng(seed)
    dirs = np.array(["N", "S", "E", "W"])
    frames = []
    for loc in ["Sydney", "Perth", "Darwin"]:
        n = days
        hum = rng.uniform(20, 100, n)
        pres = rng.normal(1013, 8, n)
        rain_mm = np.where(rng.uniform(size=n) < (hum - 40) / 80, rng.uniform(1, 20, n), 0.0)
        df = pd.DataFrame({
            "Date": pd.date_range(start, periods=n).strftime("%Y-%m-%d"),
            "Location": loc,
            "MinTemp": rng.normal(12, 4, n), "MaxTemp": rng.normal(22, 5, n),
            "Rainfall": rain_mm, "Evaporation": rng.uniform(0, 10, n), "Sunshine": rng.uniform(0, 12, n),
            "WindGustDir": rng.choice(dirs, n), "WindGustSpeed": rng.uniform(10, 60, n),
            "WindDir9am": rng.choice(dirs, n), "WindDir3pm": rng.choice(dirs, n),
            "WindSpeed9am": rng.uniform(0, 30, n), "WindSpeed3pm": rng.uniform(0, 30, n),
            "Humidity9am": hum, "Humidity3pm": np.clip(hum + rng.normal(0, 5, n), 0, 100),
            "Pressure9am": pres, "Pressure3pm": pres + rng.normal(0, 2, n),
            "Cloud9am": rng.integers(0, 9, n), "Cloud3pm": rng.integers(0, 9, n),
            "Temp9am": rng.normal(15, 4, n), "Temp3pm": rng.normal(21, 5, n),
        })
        df["RainToday"] = np.where(df["Rainfall"] >= 1, "Yes", "No")
        df["RainTomorrow"] = df["RainToday"].shift(-1)
        frames.append(df)
    out = pd.concat(frames).sort_values(["Date", "Location"]).reset_index(drop=True)
    return out[COLUMNS]


@pytest.fixture(scope="session")
def full_df() -> pd.DataFrame:
    return make_weather_df()


@pytest.fixture(scope="session")
def loaded_db(full_df, tmp_path_factory):
    """Session database holding the first 70% of the dates (the rest can be 'simulated')."""
    from src.data.make_dataset import load_csv_in_db

    cutoff = sorted(full_df["Date"].unique())[int(240 * 0.7)]
    csv = tmp_path_factory.mktemp("csv") / "initial.csv"
    full_df[full_df["Date"] <= cutoff].to_csv(csv, index=False)
    load_csv_in_db(csv)
    return cutoff


@pytest.fixture()
def model_name(monkeypatch, request):
    """A fresh registry name per test so champions never leak between tests."""
    name = f"test_{request.node.name}"[:60]
    monkeypatch.setenv("MLFLOW_MODEL_NAME", name)
    return name
