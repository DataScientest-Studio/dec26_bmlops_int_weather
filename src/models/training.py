"Train a model."

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

import src.features.build_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "model_artifacts"


def make_train_test_split(train_ratio=0.8):
    df = src.features.build_features.load_db()
    df_pp = src.features.build_features.preprocess_data(df)

    # Remove missing targets
    df_pp = df_pp.dropna(subset=["RainTomorrow"]).copy()
    df_pp["RainTomorrow"] = df_pp["RainTomorrow"].astype(int)

    # Sort data chronologically
    df_pp = df_pp.sort_values("Date")

    # Determine split date
    split_idx = int(len(df_pp) * train_ratio)
    split_date = df_pp.iloc[split_idx]["Date"]

    # Chronological split without overlapping dates
    train = df_pp[df_pp["Date"] < split_date]
    test = df_pp[df_pp["Date"] >= split_date]

    # Separate features and target
    X_train = train.drop(columns=["RainTomorrow", "Date"])
    y_train = train["RainTomorrow"]

    X_test = test.drop(columns=["RainTomorrow", "Date"])
    y_test = test["RainTomorrow"]

    return X_train, y_train, X_test, y_test

def train_model(X_train, y_train):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def save_model(model):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = MODEL_DIR / f"model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    return model_path


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = make_train_test_split()
    model = train_model(X_train, y_train)
    model_path = save_model(model)
    