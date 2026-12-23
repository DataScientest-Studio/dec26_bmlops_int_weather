import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from src.data.daily_batches import ingest_batch_df
from src.monitoring import prediction_log as pl
from src.monitoring.climatology import climatology_probs
from src.monitoring.degradation import degradation_report

NSW = ["Sydney", "SydneyAirport", "BadgerysCreek", "Penrith", "Richmond", "NorahHead", "Newcastle", "Williamtown"]
VIC = ["Melbourne", "MelbourneAirport", "Watsonia", "Ballarat", "Bendigo", "Sale", "Portland", "Dartmoor"]
INLAND = ["Canberra", "Tuggeranong", "MountGinini", "Albury", "WaggaWagga", "Cobar", "Moree"]
TROPICS = ["Darwin", "Katherine"]


def _simulate(rng, locations, dates, base_rate, inverted=False, amp=0.2):
    """Days with a predictable signal: true rain probability q = base_rate +/- amp.
    The model knows q (or the opposite if inverted); the climatology baseline only knows base_rate."""
    rows = []
    for d in dates:
        for loc in locations:
            q = base_rate + amp * rng.choice([-1, 1])
            y = int(rng.random() < q)
            p = float(np.clip(1 - q if inverted else q, 0.01, 0.99))
            rows.append({
                "logged_at": "t", "source": "test", "model_version": "1", "model_source": "m",
                "obs_date": d, "location": loc, "probability": p, "prediction": int(p > 0.5),
                "data_last_date": "2019-12-31", "is_forecast": 1, "actual": y, "matched_at": "t",
                "clim_prob": base_rate,
            })
    return pd.DataFrame(rows)


def _scenario(tmp_path, seed):
    tmp_path.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{(tmp_path / 'd.db').as_posix()}"
    pl.ensure_table(url)
    rng = np.random.default_rng(seed)
    ref = pd.date_range("2020-01-01", periods=90).strftime("%Y-%m-%d")      # reference window
    rec = pd.date_range("2020-03-31", periods=30).strftime("%Y-%m-%d")      # recent window (last 30 days)
    frames = [
        _simulate(rng, NSW, ref, 0.3), _simulate(rng, NSW, rec, 0.3, inverted=True),   # model breaks
        _simulate(rng, VIC, ref, 0.2), _simulate(rng, VIC, rec, 0.5, amp=0.25),                  # harder season, model fine
        _simulate(rng, INLAND, ref, 0.3), _simulate(rng, INLAND, rec, 0.3),            # nothing changes
        _simulate(rng, TROPICS, ref, 0.3), _simulate(rng, TROPICS, rec[:4], 0.3),      # too few recent days
    ]
    pd.concat(frames).to_sql(pl.LOG_TABLE, create_engine(url), if_exists="append", index=False)
    return url


def test_degradation_is_separated_from_seasonal_variation(tmp_path):
    """The classification is statistical, so it is checked as rates over 40 fixed random draws."""
    count = {name: {} for name in ("NSW coast", "Victoria", "Southeast inland", "Tropical north")}
    for seed in range(40):
        report = degradation_report(by="region", db_url=_scenario(tmp_path / f"s{seed}", seed))
        for s in report["segments"]:
            if s["segment"] in count:
                count[s["segment"]][s["status"]] = count[s["segment"]].get(s["status"], 0) + 1

    assert count["NSW coast"] == {"degraded": 40}                              # the model broke: always caught
    assert count["Tropical north"] == {"insufficient_data": 40}                # too few days: never judged
    assert count["Victoria"].get("seasonal_variation", 0) >= 34                # harder season, model fine
    assert count["Victoria"].get("degraded", 0) <= 3                           # ... is not called degradation
    assert count["Southeast inland"].get("stable", 0) >= 32                    # nothing changed
    assert count["Southeast inland"].get("degraded", 0) <= 3                   # ~3 % false alarms by design (z >= 2)


def test_degraded_segment_fields(tmp_path):
    report = degradation_report(by="region", db_url=_scenario(tmp_path, 0))
    nsw = next(s for s in report["segments"] if s["segment"] == "NSW coast")
    assert nsw["reference_basis"] == "all_earlier"       # only 120 days of history: no earlier year yet
    assert nsw["skill_change"] < -0.3 and nsw["z"] < -2 and nsw["p_value"] < 0.05
    assert nsw["recent"]["skill"] < 0 < nsw["reference"]["skill"]   # worse than the baseline now, better before
    assert report["degraded"] == ["NSW coast"]


def test_report_windows_and_empty_log(tmp_path):
    report = degradation_report(db_url=_scenario(tmp_path, 0), recent_days=30)
    assert report["window"] == {"anchor": "2020-04-29", "recent_after": "2020-03-30"}
    empty = degradation_report(db_url=f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    assert empty["segments"] == [] and empty["overall"] is None


def test_invalid_grouping_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        degradation_report(by="planet", db_url=f"sqlite:///{(tmp_path / 'x.db').as_posix()}")


# ---- climatology baseline -------------------------------------------------------------------------------------

@pytest.fixture()
def seasonal_history(tmp_path):
    """Three years of Sydney where it only ever rains in Jun-Aug."""
    url = f"sqlite:///{(tmp_path / 'c.db').as_posix()}"
    dates = pd.date_range("2018-01-01", "2020-12-31")
    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "location": "Sydney",
        "raintomorrow": np.where(dates.month.isin([6, 7, 8]), "Yes", "No"),
    })
    ingest_batch_df(frame, db_url=url)
    return url


def test_climatology_follows_the_season_and_uses_only_the_past(seasonal_history):
    probs = climatology_probs([("Sydney", "2020-07-15"), ("Sydney", "2020-01-15"), ("Sydney", "2018-07-15")],
                              db_url=seasonal_history)
    assert probs[("Sydney", "2020-07-15")] == 1.0
    assert probs[("Sydney", "2020-01-15")] == 0.0
    assert probs[("Sydney", "2018-07-15")] is None          # no earlier year to learn from
    assert climatology_probs([("Nowhere", "2020-07-15")], db_url=seasonal_history)[("Nowhere", "2020-07-15")] is None


def test_matching_stores_the_climatology_probability(seasonal_history):
    pl.log_predictions(["2020-07-15"], ["Sydney"], [0.8], [1], "mlflow:m@champion (v1)",
                       data_last_date="2020-07-14", db_url=seasonal_history)
    res = pl.match_outcomes(seasonal_history)
    assert res["newly_matched"] == 1 and res["climatology_filled"] == 1
    row = pd.read_sql(f"select actual, clim_prob from {pl.LOG_TABLE}", create_engine(seasonal_history)).iloc[0]
    assert row["actual"] == 1 and row["clim_prob"] == 1.0


def test_old_log_table_gets_the_new_column(tmp_path):
    from sqlalchemy import text

    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    with create_engine(url).begin() as conn:
        conn.execute(text(f"CREATE TABLE {pl.LOG_TABLE} (id INTEGER PRIMARY KEY, logged_at TEXT, source TEXT, "
                          "model_version TEXT, model_source TEXT, obs_date TEXT, location TEXT, probability REAL, "
                          "prediction INTEGER, data_last_date TEXT, is_forecast INTEGER, actual INTEGER, matched_at TEXT)"))
    pl.ensure_table(url)
    cols = [r[1] for r in create_engine(url).connect().execute(text(f"PRAGMA table_info({pl.LOG_TABLE})"))]
    assert "clim_prob" in cols


def test_same_season_reference_avoids_the_dry_season_false_alarm(tmp_path):
    """The model's edge over climatology is tiny in Aug-Sep every year (little to predict). Compared with the
    all-year average that looks like degradation; compared with Aug-Sep of the year before it is normal."""
    url = f"sqlite:///{(tmp_path / 'season.db').as_posix()}"
    pl.ensure_table(url)
    rng = np.random.default_rng(0)
    frames = []
    for d in pd.date_range("2019-01-01", "2020-09-30"):
        amp = 0.05 if d.month in (8, 9) else 0.25
        frames.append(_simulate(rng, INLAND[:4], [d.strftime("%Y-%m-%d")], 0.3, amp=amp))
    pd.concat(frames).to_sql(pl.LOG_TABLE, create_engine(url), if_exists="append", index=False)

    aware = degradation_report(by="region", db_url=url, same_season=True)["segments"][0]
    naive = degradation_report(by="region", db_url=url, same_season=False)["segments"][0]
    assert aware["reference_basis"] == "same_season_earlier_years" and aware["status"] in ("stable", "improved")
    assert naive["reference_basis"] == "all_earlier" and naive["status"] == "degraded"

