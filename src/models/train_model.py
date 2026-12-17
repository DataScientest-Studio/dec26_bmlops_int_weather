import os
import joblib
import pandas as pd
from typing import Optional
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import argparse

DB_URL = os.getenv("DATABASE_URL", "sqlite:///data/weather.db")
MODEL_PATH = os.getenv("MODEL_PATH", "models/baseline_rf.joblib")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

NUM_COLS = [
    "mintemp", "maxtemp", "rainfall", "evaporation", "sunshine",
    "windgustspeed", "windspeed9am", "windspeed3pm", "humidity9am",
    "humidity3pm", "pressure9am", "pressure3pm", "cloud9am", "cloud3pm",
    "temp9am", "temp3pm"
]
CAT_COLS = ["location", "windgustdir", "winddir9am", "winddir3pm", "raintoday"]

REGISTERED_MODEL_NAME = "weather_aus_rain_classifier"
CHAMPION_ALIAS = "champion"
PRIMARY_METRIC = "roc_auc"  # or "f1"


def run_training(n_estimators: int = 100, max_depth: Optional[int] = 12):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM weather_data WHERE raintomorrow IS NOT NULL", engine)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df = df.sort_values("date")

    # Temporal split (keeps recent data for drift testing in Phase 4)
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    X_train, y_train = train_df[NUM_COLS + CAT_COLS], (train_df["raintomorrow"] == "Yes").astype(int)
    X_test, y_test = test_df[NUM_COLS + CAT_COLS], (test_df["raintomorrow"] == "Yes").astype(int)

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])

    params = {
        "model_type": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "class_weight": "balanced",
        "random_state": 42,
    }

    clf = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ))
    ])

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)

    mlflow_info = log_and_compare_model(clf, metrics, params)
    return {**metrics, **mlflow_info}


def log_and_compare_model(model_pipeline, metrics: dict, params: dict):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    mlflow.set_experiment("weather_aus_rain_prediction")

    run_name = f"rf_trees_{params.get('n_estimators')}_depth_{params.get('max_depth')}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model_pipeline,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        new_version = str(model_info.registered_model_version)
        new_score = float(metrics[PRIMARY_METRIC])

        champion_score = None
        try:
            champ_mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
            champ_run = client.get_run(champ_mv.run_id)
            raw_champ = champ_run.data.metrics.get(PRIMARY_METRIC)
            if raw_champ is not None:
                champion_score = float(raw_champ)
        except Exception:
            champ_mv = None

        promoted = champion_score is None or new_score >= champion_score

        if promoted:
            client.set_registered_model_alias(
                name=REGISTERED_MODEL_NAME,
                alias=CHAMPION_ALIAS,
                version=new_version,
            )
            client.set_model_version_tag(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                key="status",
                value="champion",
            )
        else:
            client.set_model_version_tag(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                key="status",
                value="challenger",
            )

        return {
            "run_id": run.info.run_id,
            "version": new_version,
            "promoted_to_champion": promoted,
            "new_score": new_score,
            "previous_champion_score": champion_score,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Rain in Australia model")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=12)
    args = parser.parse_args()

    result = run_training(n_estimators=args.n_estimators, max_depth=args.max_depth)
    print("Training complete:", result)