import io

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

SAMPLE = {"date": "2020-06-15", "location": "Sydney", "humidity3pm": 85, "pressure3pm": 1002, "raintoday": "Yes"}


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
