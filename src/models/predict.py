import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    log_loss
)
import src.models.training


def predict(X_test):

    # Load trained model
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    MODEL_PATH = PROJECT_ROOT / "model_artifacts" / "model.pkl"
    model = joblib.load(MODEL_PATH)

    # Predict
    y_pred = model.predict(X_test)

    return y_pred

def probability(X_test):

    # Load trained model
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    MODEL_PATH = PROJECT_ROOT / "model_artifacts" / "model.pkl"
    model = joblib.load(MODEL_PATH)

    # Probability
    y_proba = model.predict_proba(X_test)[:, 1]

    return y_proba

def show_metrics(X_test, y_test):
    y_pred = predict(X_test)
    y_proba = probability(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(y_test, y_proba),
        "log_loss": log_loss(y_test, y_proba)
    }

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = src.models.training.make_train_test_split()
    show_metrics(X_test, y_test)
