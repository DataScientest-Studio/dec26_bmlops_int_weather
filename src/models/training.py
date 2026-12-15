"Train a model."

from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

import src.features.build_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "model_artifacts" / "model.pkl"


def make_train_test_split():
    df = src.features.build_features.load_db()
    df_pp = src.features.build_features.preprocess_data(df)

    # Remove missing targets
    df_pp = df_pp.dropna(subset=["RainTomorrow"]).copy()
    df_pp["RainTomorrow"] = df_pp["RainTomorrow"].astype(int)

    # Chronological split
    train = df_pp[df_pp["Date"] < "2016-01-01"]
    test = df_pp[df_pp["Date"] >= "2016-01-01"]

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
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = make_train_test_split()
    train_model(X_train, y_train)
