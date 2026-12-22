
"Train a model."

from datetime import datetime, timezone
import joblib
from xgboost import XGBClassifier
from src.config import PATH_MODEL_DIR
from src.features.build_features import load_db, preprocess_data
from typing import Any, Dict, Optional
import os
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, roc_auc_score
from src.config import PATH_MODEL_DIR, PROJECT_ROOT

def register_and_maybe_promote_champion(
    model,
    X_test=None,
    y_test=None,
    artifact_path: str = "model",
    metric_name: str = "roc_auc",
    min_delta: float = 0.0,
    force_promote: bool = False,
) -> dict:
    model_name = os.getenv("MLFLOW_MODEL_NAME", "weather_aus_rain_classifier")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    if not model_name:
        return {"mlflow_registered": False, "reason": "MLFLOW_MODEL_NAME not set"}

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    alias = os.getenv("MLFLOW_MODEL_ALIAS", "champion")

    candidate_score = None
    experiment = "weather_aus_rain"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        if X_test is not None and y_test is not None and len(X_test) > 0:
            preds = model.predict(X_test)
            acc = float(accuracy_score(y_test, preds))
            mlflow.log_metric("accuracy", acc)
            candidate_score = acc
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, 1]
                auc = float(roc_auc_score(y_test, probs))
                mlflow.log_metric("roc_auc", auc)
                candidate_score = auc

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=artifact_path,
            serialization_format="cloudpickle",
            registered_model_name=model_name,
        )

        versions = client.search_model_versions(f"name='{model_name}'")
        latest_version = max(versions, key=lambda v: int(v.version))
        version_str = str(latest_version.version)

        promoted = False
        champion_score = None

        try:
            champ_mv = client.get_model_version_by_alias(model_name, alias)
            champ_run = client.get_run(champ_mv.run_id)
            champion_score = champ_run.data.metrics.get(metric_name)
        except Exception:
            champ_mv = None

        if force_promote or champ_mv is None or candidate_score is None or champion_score is None:
            promoted = True
        elif candidate_score >= float(champion_score) + min_delta:
            promoted = True

        if promoted:
            client.set_registered_model_alias(model_name, alias, version_str)

        return {
            "mlflow_registered": True,
            "run_id": run.info.run_id,
            "model_name": model_name,
            "version": version_str,
            "alias": alias,
            "promoted": promoted,
            "candidate_metric": candidate_score,
            "champion_metric_before": champion_score,
        }

    
def run_training(
    n_estimators: int = 100,
    max_depth: Optional[int] = 12,
) -> Dict[str, Any]:
    """Train a model using existing pipeline helpers and return a summary dict."""
    X_train, y_train, X_test, y_test = make_train_test_split()

    model = train_model(X_train, y_train, n_estimators, max_depth)
    model_path = save_model(model)
    promotion = register_and_maybe_promote_champion(model, X_test, y_test)

    return {
        "status": "ok",
        "model_path": str(model_path),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "mlflow": promotion,
    }

def make_train_test_split(train_ratio=0.8):
    df = load_db()
    df_pp = preprocess_data(df)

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

def train_model(X_train, y_train, n_estimators=300, max_depth=5):
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def save_model(model):
    PATH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_path = PATH_MODEL_DIR / f"model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    return model_path


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = make_train_test_split()
    model = train_model(X_train, y_train)
    model_path = save_model(model)
    promotion = register_and_maybe_promote_champion(model, X_test, y_test)
    print("Saved:", model_path, "MLflow:", promotion)
    