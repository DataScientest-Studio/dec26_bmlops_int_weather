"Predict weather from a trained model."

from pathlib import Path

import joblib
import mlflow
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss
)

from src.config import PATH_MODEL_DIR, EXPERIMENT_NAME


def evaluate(X_test, y_test):
    # Determine Model URI
    run_id = get_latest_run_id()

    if run_id is None:
        raise ValueError("No training run found.")

    model_uri = f"runs:/{run_id}/model"

    # Combine for mlflow.evaluate
    eval_data = X_test.copy()
    eval_data["RainTomorrow"] = y_test

    print(f"Evaluating model: {model_uri}")

    # Ensure we log to the same experiment as training
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Model_Evaluation"):
        # Use mlflow.models.evaluate
        result = mlflow.evaluate(
            model=model_uri,
            data=eval_data,
            targets="RainTomorrow",
            model_type="classifier"
        )

        print("\nEvaluation metrics logged to MLflow:")
        # Print a clean subset of metrics
        metrics_to_show = ["accuracy_score", "f1_score", "roc_auc"]
        clean_metrics = {k: v for k, v in result.metrics.items() if k in metrics_to_show}
        print(clean_metrics)

def get_latest_run_id():
    try:
        # Search for the latest run in the experiment
        # order_by=["start_time DESC"] sorts the runs by start time in descending order
        # max_results=1 returns only the latest run
        last_run = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME], 
            order_by=["start_time DESC"], 
            max_results=1
        )
        if not last_run.empty:
            return last_run.iloc[0].run_id
    except Exception as e:
        pass
    return None

def grab_latest_model():
    latest_model_path = max(PATH_MODEL_DIR.glob("model_*.pkl"), default=None)
    return latest_model_path

def load_model(model_path: Path):
    return joblib.load(model_path)

def predict_weather(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred

def probability_weather(model, X_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    return y_prob

def evaluate_model(model, X_test, y_test):
    y_pred = predict_weather(model, X_test)
    y_prob = probability_weather(model, X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "average_precision": average_precision_score(y_test, y_prob),
        "log_loss": log_loss(y_test, y_prob)
    }
    return metrics


if __name__ == "__main__":
    pass
