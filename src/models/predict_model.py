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


def evaluate(model_uri, X_test, y_test):
    # Configure MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Combine for mlflow.evaluate
    eval_data = X_test.copy()
    eval_data["RainTomorrow"] = y_test

    with mlflow.start_run(run_name="Model_Evaluation"):
        # Use mlflow.models.evaluate
        result = mlflow.models.evaluate(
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

def get_latest_mlflow_model_uri():
    try:
        # Search for the latest run in the experiment
        # order_by=["start_time DESC"] sorts the runs by start time in descending order
        # max_results=1 returns only the latest run
        last_run = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME],
            filter_string=(
            "attributes.run_name = 'Model_Training' "
            "AND attributes.status = 'FINISHED'"
            ), 
            order_by=["start_time DESC"], 
            max_results=1
        )
        if not last_run.empty:
            latest_run_id = last_run.iloc[0].run_id
            latest_model_uri = f"runs:/{latest_run_id}/model"
            return latest_model_uri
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
    from src.models.train_model import make_train_test_split


    # MLflow test
    X_train, y_train, X_test, y_test = make_train_test_split()
    model_uri = get_latest_mlflow_model_uri()
    # explizit call of model version via names
    # model_uri = "models:/RainTomorrowClassifier/1"
    # explizit call of model version via run_id
    # run_id = "b9fc446052de4ad4b2b367f6e96c052a"
    # model_uri = f"runs:/{run_id}/model"
    evaluate(model_uri, X_test, y_test)
