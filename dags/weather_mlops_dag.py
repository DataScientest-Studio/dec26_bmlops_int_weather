"""Daily pipeline: ingest new observations -> retrain -> report the champion decision.

Airflow only orchestrates: every step is an HTTP call to the API container, which owns the
database, the models and MLflow. This keeps the Airflow image minimal and avoids sharing files
between containers.
"""
import os
from datetime import datetime, timedelta
from typing import Any, Dict

import requests
from airflow import DAG
from airflow.decorators import task

API_BASE_URL = os.getenv("MODEL_API_URL", "http://api:8000")
INGEST_SOURCE = os.getenv("INGEST_SOURCE", "simulation")  # "simulation" or "open_meteo"
INGEST_DAYS_PER_RUN = int(os.getenv("INGEST_DAYS_PER_RUN", "1"))

DEFAULT_ARGS = {
    "owner": "mlops-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=15),
}


with DAG(
    dag_id="weather_aus_etl_train_promote",
    description="Daily ingestion, model training and champion/challenger decision, all through the API.",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["mlops", "weather", "mlflow", "fastapi"],
) as dag:

    @task
    def ingest_data() -> Dict[str, Any]:
        """Step 1: POST /data/ingest - add the next day(s) of observations to the database."""
        response = requests.post(
            f"{API_BASE_URL}/data/ingest",
            json={"source": INGEST_SOURCE, "days": INGEST_DAYS_PER_RUN},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    @task
    def train_and_evaluate_model(ingest_summary: Dict[str, Any], n_estimators: int = 300, max_depth: int = 5) -> Dict[str, Any]:
        """Step 2: POST /training/ - train a challenger; the API compares it with the champion on the same test set."""
        response = requests.post(
            f"{API_BASE_URL}/training/",
            json={"n_estimators": n_estimators, "max_depth": max_depth},
            timeout=600,
        )
        response.raise_for_status()
        return {"ingest": ingest_summary, "training": response.json()}

    @task
    def report_decision(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Step 3: surface the promote / keep-champion decision in the task log and XCom."""
        mlflow_info = payload["training"].get("mlflow", {})
        summary = {
            "new_version": mlflow_info.get("version"),
            "promoted": mlflow_info.get("promoted"),
            "reason": mlflow_info.get("reason"),
            "candidate_roc_auc": mlflow_info.get("candidate_metric"),
            "champion_roc_auc_same_test": mlflow_info.get("champion_metric_same_test"),
            "champion_version_before": mlflow_info.get("champion_version"),
            "rows_inserted_today": payload["ingest"].get("rows_inserted"),
            "data_up_to": payload["ingest"].get("new_last_date") or payload["ingest"].get("last_date"),
        }
        print(summary)
        return summary

    ingested = ingest_data()
    trained = train_and_evaluate_model(ingested)
    report_decision(trained)
