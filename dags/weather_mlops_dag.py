"""Daily pipeline: ingest -> score with the current champion and match outcomes -> retraining decision ->
train or skip -> report.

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
    def score_and_match(ingest_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Step 2: the CURRENT champion predicts the day just ingested (before retraining on it),
        the predictions are logged, and every logged prediction whose label is now known gets its outcome."""
        scored = requests.post(
            f"{API_BASE_URL}/monitoring/score-new-rows",
            json={"after_date": ingest_summary.get("previous_last_date")},
            timeout=300,
        )
        scored.raise_for_status()
        matched = requests.post(f"{API_BASE_URL}/monitoring/match-outcomes", timeout=60)
        matched.raise_for_status()
        summary = requests.get(f"{API_BASE_URL}/monitoring/prediction-log/summary", timeout=60)
        summary.raise_for_status()
        segments = requests.get(f"{API_BASE_URL}/monitoring/prediction-log/segments", timeout=60)
        segments.raise_for_status()
        degradation = requests.get(f"{API_BASE_URL}/monitoring/prediction-log/degradation", timeout=120)
        degradation.raise_for_status()
        return {"ingest": ingest_summary, "scored": scored.json(), "matched": matched.json(),
                "production": summary.json(), "segments": segments.json(), "degradation": degradation.json()}

    @task
    def decide_retrain(monitored: Dict[str, Any]) -> Dict[str, Any]:
        """Step 3: POST /monitoring/retrain-decision - persistent degradation (3 checks in a row, at least 14 days since
        the last training) or the 90-day fallback. The decision and its reason are stored by the API."""
        response = requests.post(f"{API_BASE_URL}/monitoring/retrain-decision", json={}, timeout=180)
        response.raise_for_status()
        return response.json()

    @task.branch
    def choose_path(decision: Dict[str, Any]) -> str:
        return "train_and_evaluate_model" if decision["action"] == "train" else "skip_training"

    @task
    def train_and_evaluate_model(decision: Dict[str, Any], n_estimators: int = 300, max_depth: int = 5) -> Dict[str, Any]:
        """Step 4a: POST /training/ - train a challenger; the API compares it with the champion on the same test set."""
        response = requests.post(
            f"{API_BASE_URL}/training/",
            json={"n_estimators": n_estimators, "max_depth": max_depth, "trigger": decision["reason_code"]},
            timeout=600,
        )
        response.raise_for_status()
        return response.json()

    @task
    def skip_training(decision: Dict[str, Any]) -> Dict[str, Any]:
        """Step 4b: no retraining today; the champion stays."""
        print(f"Retraining skipped: {decision['reason']}")
        return {"skipped": True}

    @task(trigger_rule="none_failed_min_one_success")
    def report_decision(monitored: Dict[str, Any], decision: Dict[str, Any], training: Any = None) -> Dict[str, Any]:
        """Step 5: one summary line per day: data, production performance, retrain decision and champion outcome."""
        mlflow_info = (training or {}).get("mlflow", {})
        summary = {
            "data_up_to": monitored["ingest"].get("new_last_date") or monitored["ingest"].get("last_date"),
            "rows_inserted_today": monitored["ingest"].get("rows_inserted"),
            "predictions_scored_today": monitored["scored"].get("scored"),
            "production_matched_total": monitored["production"].get("matched"),
            "production_metrics": monitored["production"].get("metrics"),
            "regions_needing_attention": monitored["segments"].get("needs_attention", []),
            "regions_degraded": monitored["degradation"].get("degraded", []),
            "degradation_overall": (monitored["degradation"].get("overall") or {}).get("status"),
            "retrain_action": decision["action"],
            "retrain_reason": decision["reason"],
            "degradation_streaks": decision["streaks"],
            "days_since_training": decision["days_since_training"],
            "new_version": mlflow_info.get("version"),
            "promoted": mlflow_info.get("promoted"),
            "promotion_reason": mlflow_info.get("reason"),
            "candidate_roc_auc": mlflow_info.get("candidate_metric"),
            "champion_roc_auc_same_test": mlflow_info.get("champion_metric_same_test"),
        }
        print(summary)
        return summary

    ingested = ingest_data()
    monitored = score_and_match(ingested)
    decision = decide_retrain(monitored)
    branch = choose_path(decision)
    trained = train_and_evaluate_model(decision)
    skipped = skip_training(decision)
    branch >> [trained, skipped]
    report = report_decision(monitored, decision, trained)
    skipped >> report
