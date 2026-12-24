import io

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

SAMPLE = {"location": "Sydney", "humidity3pm": 85, "pressure3pm": 1002, "raintoday": "Yes"}


@pytest.fixture()
def client(loaded_db, model_name):
    return TestClient(app, raise_server_exceptions=False)


def test_root_and_missing_legacy_endpoint(client):
    assert client.get("/").status_code == 200
    assert client.post("/predict/legacy", json={}).status_code == 404


def test_train_then_predict_uses_champion(client):
    r = client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    assert r.status_code == 200, r.text
    assert r.json()["mlflow"]["promoted"] is True

    health = client.get("/health")
    assert health.status_code == 200

    p = client.post("/predict/", json={"records": SAMPLE})
    assert p.status_code == 200, p.text
    body = p.json()
    assert body["count"] == 1
    assert 0.0 <= body["probabilities"][0] <= 1.0
    assert "champion" in body["active_model_source"]


def test_predict_batch(client):
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    r = client.post("/predict/", json={"records": [SAMPLE, dict(SAMPLE, humidity3pm=20)]})
    assert r.status_code == 200 and r.json()["count"] == 2


def test_training_rejects_invalid_params(client):
    assert client.post("/training/", json={"n_estimators": 1}).status_code == 422


def test_upload_appends_rows_and_trains(client, full_df, loaded_db):
    new = full_df[full_df["Date"] > loaded_db].head(30)
    buf = io.BytesIO(new.to_csv(index=False).encode())
    r = client.post("/training/upload", files={"file": ("new.csv", buf, "text/csv")})
    assert r.status_code == 200, r.text
    assert r.json()["mlflow"]["mlflow_registered"] is True


def test_upload_without_required_columns_fails(client):
    buf = io.BytesIO(b"foo,bar\n1,2\n")
    assert client.post("/training/upload", files={"file": ("x.csv", buf, "text/csv")}).status_code in (400, 500)


def test_ingest_simulation_adds_next_days(client, full_df, loaded_db, tmp_path, monkeypatch):
    import src.data.daily_batches as db

    source = tmp_path / "source.csv"
    full_df.to_csv(source, index=False)
    monkeypatch.setattr(db, "SIMULATION_SOURCE_CSV", source)

    r = client.post("/data/ingest", json={"days": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "simulation" and body["status"] == "ingested"
    assert len(body["dates"]) == 2 and body["dates"][0] > loaded_db


def test_ingest_open_meteo_is_wired(client, monkeypatch):
    import pandas as pd
    import src.api.main as api

    monkeypatch.setattr(api, "fetch_open_meteo_recent_batch", lambda days_ago=1: pd.DataFrame(
        [{"date": "2030-01-01", "location": "Sydney", "mintemp": 10.0}]))
    monkeypatch.setattr(api, "ingest_batch_df", lambda df, **kwargs: len(df))  # do not write a 2030 row to the shared DB
    r = client.post("/data/ingest", json={"source": "open_meteo"})
    assert r.status_code == 200, r.text
    assert r.json()["rows_fetched"] == 1


def test_predict_returns_model_version(client):
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    body = client.post("/predict/", json={"records": SAMPLE}).json()
    assert body["model_version"] == "1"


def test_monitoring_data_status(client, loaded_db):
    r = client.get("/monitoring/data-status")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["rows"] > 0 and body["locations"] == 3 and body["last_date"] >= loaded_db


def _log_count():
    from sqlalchemy import create_engine, text

    from src.data.daily_batches import DB_URL
    from src.monitoring.prediction_log import LOG_TABLE, ensure_table

    ensure_table()
    with create_engine(DB_URL).connect() as conn:
        return conn.execute(text(f"select count(*) from {LOG_TABLE}")).scalar()


def test_predict_writes_a_log_row(client):
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    before = _log_count()
    client.post("/predict/", json={"records": dict(SAMPLE, date="2031-01-01")})
    assert _log_count() == before + 1


def test_prediction_logging_can_be_disabled(client, monkeypatch):
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    monkeypatch.setenv("PREDICTION_LOGGING", "off")
    before = _log_count()
    assert client.post("/predict/", json={"records": SAMPLE}).status_code == 200
    assert _log_count() == before


def test_logging_failure_does_not_break_predict(client, monkeypatch):
    import src.api.main as api

    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(api, "log_predictions", boom)
    assert client.post("/predict/", json={"records": SAMPLE}).status_code == 200


def test_daily_sequence_ingest_score_match_summary(client, full_df, tmp_path, monkeypatch):
    """The DAG order: ingest a day -> score it with the champion -> match -> production metrics."""
    import src.data.daily_batches as db

    source = tmp_path / "source.csv"
    full_df.to_csv(source, index=False)
    monkeypatch.setattr(db, "SIMULATION_SOURCE_CSV", source)
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3})

    before = client.get("/monitoring/prediction-log/summary").json()["matched"]
    ingest = client.post("/data/ingest", json={"days": 2}).json()
    scored = client.post("/monitoring/score-new-rows", json={"after_date": ingest["previous_last_date"]})
    assert scored.status_code == 200, scored.text
    assert scored.json()["scored"] == ingest["rows_inserted"] > 0
    assert client.post("/monitoring/score-new-rows", json={"after_date": ingest["previous_last_date"]}).json()["scored"] == 0

    matched = client.post("/monitoring/match-outcomes").json()
    assert matched["newly_matched"] >= scored.json()["scored"] - 3   # last day's label may be missing in the source

    summary = client.get("/monitoring/prediction-log/summary").json()
    assert summary["matched"] > before and summary["metrics"]["n"] == summary["matched"]
    assert 0.0 <= summary["metrics"]["accuracy"] <= 1.0


def test_segments_endpoint(client):
    r = client.get("/monitoring/prediction-log/segments")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["by"] == "region" and "segments" in body
    assert client.get("/monitoring/prediction-log/segments?by=location").status_code == 200
    assert client.get("/monitoring/prediction-log/segments?by=planet").status_code == 422


def test_degradation_endpoint(client):
    r = client.get("/monitoring/prediction-log/degradation")
    assert r.status_code == 200, r.text
    assert r.json()["by"] == "region" and "segments" in r.json()
    assert client.get("/monitoring/prediction-log/degradation?same_season=false").status_code == 200
    assert client.get("/monitoring/prediction-log/degradation?by=planet").status_code == 422


def test_training_is_recorded_and_the_rule_sees_it(client):
    client.post("/training/", json={"n_estimators": 20, "max_depth": 3, "trigger": "unit-test"})
    history = client.get("/monitoring/retrain-decisions").json()
    assert history["training_events"][0]["trigger"] == "unit-test"

    decision = client.post("/monitoring/retrain-decision", json={"dry_run": True})
    assert decision.status_code == 200, decision.text
    body = decision.json()
    assert body["days_since_training"] == 0 and body["recorded"] is False
    assert body["params"] == {"consecutive_checks": 3, "min_gap_days": 14, "fallback_days": 90,
                              "require_same_season": True}
    assert body["action"] == "skip"
