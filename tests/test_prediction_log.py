import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.data.daily_batches import ingest_batch_df
from src.monitoring import prediction_log as pl


@pytest.fixture()
def db(tmp_path, full_df):
    """DB with the first 100 days; the rest of full_df plays the role of the future."""
    url = f"sqlite:///{(tmp_path / 'log.db').as_posix()}"
    dates = sorted(full_df["Date"].unique())
    ingest_batch_df(full_df[full_df["Date"] <= dates[99]], db_url=url)
    return url, dates


def _rows(url):
    return pd.read_sql(text(f"select * from {pl.LOG_TABLE}"), create_engine(url))


def test_forecast_is_matched_after_the_label_arrives(db, full_df):
    url, dates = db
    future = full_df[full_df["Date"] == dates[100]]
    pl.log_predictions(list(future["Date"]), list(future["Location"]), [0.9, 0.1, 0.8], [1, 0, 1],
                       "mlflow:m@champion (v4)", db_url=url)
    logged = _rows(url)
    assert (logged["is_forecast"] == 1).all() and (logged["model_version"] == "4").all()
    assert logged["actual"].isna().all()

    waiting = pl.match_outcomes(url)  # label not there yet
    assert waiting["newly_matched"] == 0 and waiting["still_pending"] == 3

    ingest_batch_df(future, db_url=url)
    assert pl.match_outcomes(url)["newly_matched"] == 3
    expected = future.set_index("Location")["RainTomorrow"].map({"Yes": 1, "No": 0})
    matched = _rows(url).set_index("location")["actual"]
    assert matched.sort_index().tolist() == expected.sort_index().tolist()
    assert pl.match_outcomes(url)["newly_matched"] == 0  # idempotent


def test_prediction_for_an_already_labelled_date_is_not_a_forecast(db, full_df):
    url, dates = db
    old = full_df[full_df["Date"] == dates[10]].head(1)
    pl.log_predictions(list(old["Date"]), list(old["Location"]), [0.5], [1], "local", db_url=url)
    assert _rows(url)["is_forecast"].tolist() == [0]
    pl.match_outcomes(url)
    assert pl.summary(url)["logged"] == 0                      # excluded by default
    assert pl.summary(url, forecasts_only=False)["matched"] == 1


def test_prediction_without_date_is_logged_but_unmatchable(db):
    url, _ = db
    pl.log_predictions([None], ["Sydney"], [0.3], [0], "local", db_url=url)
    summary = pl.summary(url, forecasts_only=False)
    assert summary["logged"] == 1 and summary["without_date"] == 1 and summary["matched"] == 0


def test_summary_metrics_and_model_versions(db, full_df):
    url, dates = db
    day = full_df[full_df["Date"] == dates[100]].reset_index(drop=True)
    actual = day["RainTomorrow"].map({"Yes": 1, "No": 0}).tolist()
    good = [0.9 if a else 0.1 for a in actual]             # perfect model, version 1
    bad = [0.1 if a else 0.9 for a in actual]              # inverted model, version 2
    for probs, version in ((good, 1), (bad, 2)):
        pl.log_predictions(list(day["Date"]), list(day["Location"]), probs, [int(p > 0.5) for p in probs],
                           f"mlflow:m@champion (v{version})", db_url=url)
    ingest_batch_df(day, db_url=url)
    pl.match_outcomes(url)
    s = pl.summary(url)
    assert s["matched"] == 6 and s["pending"] == 0
    assert s["by_model_version"]["1"]["accuracy"] == 1.0
    assert s["by_model_version"]["2"]["accuracy"] == 0.0
    if len(set(actual)) == 2:
        assert s["by_model_version"]["1"]["roc_auc"] == 1.0 and s["by_model_version"]["2"]["roc_auc"] == 0.0


def test_length_mismatch_is_rejected(db):
    with pytest.raises(ValueError):
        pl.log_predictions(["2020-01-01"], ["Sydney", "Perth"], [0.5], [1], "local", db_url=db[0])


def test_scoring_before_the_first_training_is_not_an_error(loaded_db, monkeypatch):
    import src.models.predict_model as pm
    from src.monitoring.scoring import score_new_rows

    def no_model(force_reload=False):
        raise FileNotFoundError("no model yet")

    monkeypatch.setattr(pm, "load_champion_or_local_model", no_model)
    result = score_new_rows()
    assert result["scored"] == 0 and "no model" in result["note"]
