"Predict weather from a trained model."

from pathlib import Path

import joblib
import pandas as pd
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
from src.config import PATH_MODEL_DIR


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

def show_metrics(model, X_test, y_test):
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

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = src.models.training.make_train_test_split()
    show_metrics(X_test, y_test)
