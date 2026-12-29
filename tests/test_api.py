"""API endpoints, input validation and champion loading."""

import io
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api.main as api
import src.data.daily_batches as db
import src.models.predict_model as serving


SAMPLE = {
    "date": "2020-06-15",
    "location": "Sydney",
    "humidity3pm": 85,
    "pressure3pm": 1002,
    "raintoday": "Yes",
}
OBSERVATION = {"date": "2020-06-15", "location": "Sydney", "rainfall": None}


@pytest.fixture()
def client(loaded_db, model_name):
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture
def loader(monkeypatch):
    """Start with an empty cache and simulate only the MLflow lookup."""
    monkeypatch.setattr(serving, "_CACHED_MODEL", None)
    monkeypatch.setattr(serving, "_CACHED_SOURCE", None)
    mock = Mock()
    monkeypatch.setattr(serving, "_load_mlflow_champion", mock)
    return mock


def fake_champion():
    """Small stand-in for a binary classifier, with the same prediction methods."""
    model = Mock(spec=["feature_names_in_", "predict", "predict_proba"])
    model.feature_names_in_ = ["Rainfall", "Date_sin", "Location_Perth"]
    model.predict.side_effect = lambda X: np.ones(len(X), dtype=int)
    model.predict_proba.side_effect = lambda X: np.tile([0.2, 0.8], (len(X), 1))
    return model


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
    source = tmp_path / "source.csv"
    full_df.to_csv(source, index=False)
    monkeypatch.setattr(db, "SIMULATION_SOURCE_CSV", source)

    r = client.post("/data/ingest", json={"days": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source"] == "simulation" and body["status"] == "ingested"
    assert len(body["dates"]) == 2 and body["dates"][0] > loaded_db


def test_ingest_open_meteo_is_wired(client, monkeypatch):
    monkeypatch.setattr(api, "fetch_open_meteo_recent_batch", lambda days_ago=1: pd.DataFrame(
        [{"date": "2030-01-01", "location": "Sydney", "mintemp": 10.0}]))
    r = client.post("/data/ingest", json={"source": "open_meteo"})
    assert r.status_code == 200, r.text
    assert r.json()["rows_fetched"] == 1


def test_predict_without_champion_returns_503(client, loader):
    loader.side_effect = RuntimeError("Simulated registry outage")
    response = client.post("/predict/", json={"records": OBSERVATION})
    assert response.status_code == 503, response.text
    loader.assert_called_once()


def test_health_without_champion_is_degraded(client, loader):
    loader.side_effect = RuntimeError("Simulated registry outage")
    response = client.get("/health")
    assert response.json()["status"] == "degraded"


def test_failed_reload_keeps_cached_champion(client, loader):
    loader.return_value = (fake_champion(), "v1")
    payload = {"records": OBSERVATION}
    first = client.post("/predict/", json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["active_model_source"] == "v1"

    loader.side_effect = RuntimeError("Simulated registry outage")
    failed = client.post("/model/reload")
    assert failed.status_code == 503, failed.text

    second = client.post("/predict/", json=payload)
    assert second.status_code == 200, second.text
    assert second.json() == first.json()
    assert loader.call_count == 2  # Initial load and forced reload only.


def test_successful_reload_replaces_cached_champion(client, loader):
    loader.return_value = (fake_champion(), "v1")
    assert client.post("/model/reload").status_code == 200
    loader.return_value = (fake_champion(), "v2")
    assert client.post("/model/reload").status_code == 200
    response = client.post("/predict/", json={"records": OBSERVATION})
    assert response.json()["active_model_source"] == "v2"
    assert loader.call_count == 2


def test_training_reload_failure_returns_503(client, loader, monkeypatch):
    # Simulate successful training. Only the subsequent reload should fail.
    training = Mock(return_value={"status": "ok"})
    monkeypatch.setattr(api, "run_training", training)
    loader.side_effect = RuntimeError("Simulated registry outage")
    response = client.post("/training/", json={})
    assert response.status_code == 503, response.text
    training.assert_called_once()
    loader.assert_called_once()


def test_upload_reload_failure_returns_503(client, loader, monkeypatch):
    # Avoid database writes, model files and real retraining.
    monkeypatch.setattr(api, "append_data", Mock())
    monkeypatch.setattr(api, "make_train_test_split", Mock(return_value=(None,) * 4))
    monkeypatch.setattr(api, "train_model", Mock())
    monkeypatch.setattr(api, "save_model", Mock(return_value="test.pkl"))
    register = Mock(return_value={"promoted": True})
    monkeypatch.setattr(api, "register_and_maybe_promote_champion", register)
    loader.side_effect = RuntimeError("Simulated registry outage")
    csv = b"Date,Location,Rainfall,RainTomorrow\n2020-06-15,Sydney,0,No\n"
    response = client.post("/training/upload", files={"file": ("sample.csv", csv, "text/csv")})
    assert response.status_code == 503, response.text
    register.assert_called_once()
    loader.assert_called_once()


def test_batch_preserves_missing_values_and_real_zeros(client, loader):
    model = fake_champion()
    loader.return_value = (model, "v1")
    rows = [OBSERVATION, dict(OBSERVATION, rainfall=0.0, date="2020-01-01")]
    response = client.post("/predict/", json={"records": rows, "return_probabilities": False})
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 2
    assert "probabilities" not in response.json()
    model.predict_proba.assert_not_called()

    # Inspect the values that actually reached the classifier.
    X = model.predict.call_args.args[0]
    assert pd.isna(X["Rainfall"].iloc[0])
    assert X["Rainfall"].iloc[1] == 0.0
    assert X["Date_sin"].nunique() == 2
    assert (X["Location_Perth"] == 0).all()


@pytest.mark.parametrize("missing", ["date", "location"])
def test_required_prediction_fields(client, loader, missing):
    record = OBSERVATION.copy()
    del record[missing]
    response = client.post("/predict/", json={"records": record})
    assert response.status_code == 422, response.text
    loader.assert_not_called()


def test_predict_returns_model_version(client):
    r = client.post("/training/", json={"n_estimators": 20, "max_depth": 3})
    assert r.status_code == 200, r.text

    response = client.post("/predict/", json={"records": SAMPLE})
    assert response.status_code == 200, response.text

    body = response.json()
    assert body["model_version"] == "1"


def test_monitoring_data_status(client, loaded_db):
    r = client.get("/monitoring/data-status")
    assert r.status_code == 200, r.text

    body = r.json()
    assert body["rows"] > 0
    assert body["locations"] == 3
    assert body["last_date"] >= loaded_db