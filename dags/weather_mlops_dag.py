import os
from datetime import datetime, timedelta
from typing import Any, Dict

import requests
from airflow import DAG
from airflow.decorators import task

API_BASE_URL = os.getenv("MODEL_API_URL", "http://localhost:8000")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "weather_aus_rain_classifier")

DEFAULT_ARGS = {
    "owner": "mlops-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=15),
}


with DAG(
    dag_id="weather_aus_etl_train_promote",
    description="Daily ETL batch ingestion, model training via FastAPI, and MLflow @champion promotion check.",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["mlops", "weather", "mlflow", "fastapi"],
) as dag:

    @task
    def extract_transform_load_data(use_open_meteo: bool = False, days_ago: int = 1) -> Dict[str, Any]:
        """Step 1: Ingest the next simulated daily batch or recent Open-Meteo data into the DB."""
        from src.data.make_dataset import (
            fetch_open_meteo_recent_batch,
            ingest_batch_df,
            simulate_next_day_batch,
        )

        if use_open_meteo:
            df = fetch_open_meteo_recent_batch(days_ago=days_ago)
            inserted = ingest_batch_df(df)
            return {
                "source": "open_meteo",
                "rows_fetched": len(df),
                "rows_inserted": inserted,
            }

        result = simulate_next_day_batch()
        return {
            "source": "daily_batch",
            **result,
        }

    @task
    def train_and_evaluate_model(
        etl_summary: Dict[str, Any],
        n_estimators: int = 100,
        max_depth: int = 12,
    ) -> Dict[str, Any]:
        """Step 2: Call FastAPI POST /training/ to train, evaluate, and log a candidate model."""
        response = requests.post(
            f"{API_BASE_URL}/training/",
            json={
                "n_estimators": n_estimators,
                "max_depth": max_depth,
            },
            timeout=300,
        )
        response.raise_for_status()
        training_result = response.json()
        return {
            "etl_summary": etl_summary,
            "training_result": training_result,
        }

    @task
    def determine_production_model(train_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Step 3: Verify MLflow @champion status and active model URI after training."""
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        training_result = train_payload.get("training_result", {})

        champion_version = None
        champion_run_id = None
        champion_roc_auc = None

        try:
            mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
            champion_version = mv.version
            champion_run_id = mv.run_id
            run = client.get_run(mv.run_id)
            champion_roc_auc = run.data.metrics.get("roc_auc")
        except Exception as exc:
            champion_version = f"unavailable ({exc})"

        return {
            "model_name": MODEL_NAME,
            "champion_alias": "@champion",
            "champion_version": champion_version,
            "champion_run_id": champion_run_id,
            "champion_roc_auc": champion_roc_auc,
            "promoted_in_run": training_result.get("promoted_to_champion"),
            "active_model_source": training_result.get("active_model_source"),
        }

    etl_out = extract_transform_load_data(use_open_meteo=False)
    train_out = train_and_evaluate_model(etl_out, n_estimators=100, max_depth=12)
    determine_production_model(train_out)