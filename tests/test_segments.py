import pandas as pd
import pytest

from src.config import PATH_DIR_CSV
from src.data.daily_batches import ingest_batch_df
from src.monitoring import prediction_log as pl
from src.monitoring.regions import REGION_BY_LOCATION, REGIONS, UNKNOWN_REGION, region_of
from src.monitoring.segments import segment_report, wilson_interval


def test_every_dataset_location_has_exactly_one_region():
    assert len(REGION_BY_LOCATION) == sum(len(v) for v in REGIONS.values())  # no location listed twice
    locations = pd.read_csv(PATH_DIR_CSV / "weatherAUS.csv", usecols=["Location"])["Location"].unique()
    assert len(locations) == 49
    assert [loc for loc in locations if region_of(loc) == UNKNOWN_REGION] == []


def test_wilson_interval_known_values():
    low, high = wilson_interval(50, 100)
    assert (low, high) == (0.4038, 0.5962)
    assert wilson_interval(0, 0) is None
    assert wilson_interval(10, 10)[1] == 1.0


@pytest.fixture()
def scenario(tmp_path, full_df):
    """Sydney predicted perfectly, Perth predicted exactly wrong, Darwin only 5 days (too few to judge)."""
    url = f"sqlite:///{(tmp_path / 's.db').as_posix()}"
    dates = sorted(full_df["Date"].unique())
    ingest_batch_df(full_df[full_df["Date"] <= dates[99]], db_url=url)
    window = full_df[(full_df["Date"] > dates[99]) & (full_df["Date"] <= dates[159])]
    window = window[(window["Location"] != "Darwin") | (window["Date"] <= dates[104])]
    actual = window["RainTomorrow"].map({"Yes": 1, "No": 0}).to_numpy()
    wrong = (window["Location"] == "Perth").to_numpy()
    probs = [0.1 if (a == 1) == w else 0.9 for a, w in zip(actual, wrong)]   # inverted for Perth only
    pl.log_predictions(list(window["Date"]), list(window["Location"]), probs, [int(p > 0.5) for p in probs],
                       "mlflow:m@champion (v1)", data_last_date=dates[99], db_url=url)
    ingest_batch_df(window, db_url=url)
    pl.match_outcomes(url)
    return url, dates


def test_collapsed_region_is_flagged_while_overall_looks_acceptable(scenario):
    url, _ = scenario
    report = segment_report(by="region", min_n=30, db_url=url)
    by_name = {s["segment"]: s for s in report["segments"]}

    assert by_name["NSW coast"]["status"] == "ok" and by_name["NSW coast"]["accuracy"] == 1.0
    assert by_name["Southwest WA"]["status"] == "attention"
    assert set(by_name["Southwest WA"]["reasons"]) == {"no_skill_vs_climatology", "worse_than_overall"}
    assert by_name["Tropical north"]["status"] == "insufficient_data" and by_name["Tropical north"]["n"] == 5
    assert report["needs_attention"] == ["Southwest WA"]
    assert report["overall"]["accuracy"] > 0.5          # the average still looks "acceptable"
    assert report["segments"][0]["segment"] == "Southwest WA"   # worst first


def test_by_location_and_since_filter(scenario):
    url, dates = scenario
    by_loc = segment_report(by="location", db_url=url)
    assert {s["segment"] for s in by_loc["segments"]} == {"Sydney", "Perth", "Darwin"}
    recent = segment_report(by="location", since=dates[150], db_url=url)
    assert recent["matched"] < by_loc["matched"]
    assert all(s["status"] == "insufficient_data" for s in recent["segments"])


def test_empty_log_gives_empty_report(tmp_path):
    report = segment_report(db_url=f"sqlite:///{(tmp_path / 'e.db').as_posix()}")
    assert report["overall"] is None and report["segments"] == []


def test_invalid_grouping_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        segment_report(by="planet", db_url=f"sqlite:///{(tmp_path / 'e.db').as_posix()}")
