import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.monitoring import retrain_policy as rp


def report(*degraded, overall="stable", basis="same_season_earlier_years"):
    """A stand-in for the degradation report: which regions are degraded today (and how reliable that is)."""
    segments = [{"segment": name, "status": "degraded", "reference_basis": basis} for name in degraded]
    return lambda **kwargs: {"degraded": list(degraded), "segments": segments,
                             "overall": {"status": overall, "reference_basis": basis}}


@pytest.fixture()
def url(tmp_path):
    return f"sqlite:///{(tmp_path / 'policy.db').as_posix()}"


def day(n, start="2021-02-01"):
    return (pd.Timestamp(start) + pd.Timedelta(days=n)).strftime("%Y-%m-%d")


def decide(url, as_of, *degraded, **kwargs):
    return rp.evaluate_retrain(as_of=as_of, report_fn=report(*degraded, **kwargs.pop("rep", {})), db_url=url, **kwargs)


def test_first_ever_decision_trains(url):
    d = decide(url, "2021-01-10")
    assert d["action"] == "train" and d["reason_code"] == "no_training_recorded"


def test_nothing_wrong_means_no_training(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    d = decide(url, "2021-01-10")
    assert d["action"] == "skip" and d["reason_code"] == "no_trigger" and d["days_since_training"] == 9


def test_three_consecutive_degraded_checks_trigger_a_retrain(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    first, second, third = (decide(url, day(i), "NSW coast") for i in range(3))
    assert (first["action"], first["streaks"]) == ("skip", {"NSW coast": 1})
    assert (second["action"], second["streaks"]) == ("skip", {"NSW coast": 2})
    assert third["action"] == "train" and third["reason_code"] == "persistent_degradation"
    assert third["persistent"] == ["NSW coast"]


def test_one_good_day_breaks_the_streak(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    actions = [decide(url, day(0), "NSW coast"), decide(url, day(1), "NSW coast"), decide(url, day(2)),
               decide(url, day(3), "NSW coast"), decide(url, day(4), "NSW coast")]
    assert [a["action"] for a in actions] == ["skip"] * 5
    assert actions[4]["streaks"] == {"NSW coast": 2}


def test_minimum_gap_between_retrains(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    results = [decide(url, day(i, "2021-01-04"), "Victoria") for i in range(12)]   # Jan 4 .. Jan 15
    assert [r["action"] for r in results[:-1]] == ["skip"] * 11
    assert results[2]["reason_code"] == "gap_not_elapsed"                  # 3 checks, but only 5 days after training
    assert results[-1]["action"] == "train" and results[-1]["days_since_training"] == 14


def test_a_new_model_starts_with_a_clean_slate(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    decide(url, "2021-02-01", "Victoria")
    decide(url, "2021-02-02", "Victoria")                                   # streak 2 ...
    rp.record_training_event("manual", "2", True, data_up_to="2021-02-02", db_url=url)   # ... then retrained
    d = decide(url, "2021-02-03", "Victoria")
    assert d["streaks"] == {"Victoria": 1}                                  # earlier checks belong to the old model


def test_scheduled_fallback_after_90_days(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    assert decide(url, "2021-03-31")["action"] == "skip"                    # day 89
    d = decide(url, "2021-04-01")                                           # day 90
    assert d["action"] == "train" and d["reason_code"] == "scheduled_fallback"


def test_overall_degradation_counts_as_well(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    results = [decide(url, day(i), rep={"overall": "degraded"}) for i in range(3)]
    assert results[2]["action"] == "train" and results[2]["persistent"] == ["ALL"]


def test_parameters_can_be_changed(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    d = decide(url, "2021-01-20", "Victoria", consecutive_checks=1, min_gap_days=5)
    assert d["action"] == "train" and d["params"] == {"consecutive_checks": 1, "min_gap_days": 5, "fallback_days": 90,
                                "require_same_season": True}


def test_one_decision_per_day_and_dry_run(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    dry = decide(url, "2021-01-10", dry_run=True)
    assert dry["recorded"] is False and rp.decision_history(db_url=url)["decisions"] == []
    first, again = decide(url, "2021-01-10"), decide(url, "2021-01-10", "Victoria")
    assert first["repeated"] is False and again["repeated"] is True and again["degraded_now"] == []
    with create_engine(url).connect() as conn:
        assert conn.execute(text(f"select count(*) from {rp.DECISIONS_TABLE}")).scalar() == 1


def test_history_lists_decisions_and_trainings(url):
    rp.record_training_event("scheduled_fallback", "3", False, data_up_to="2021-01-01", db_url=url)
    decide(url, "2021-01-05")
    history = rp.decision_history(db_url=url)
    assert history["decisions"][0]["reason_code"] == "no_trigger"
    assert history["training_events"][0]["trigger"] == "scheduled_fallback"
    assert history["training_events"][0]["promoted"] == 0


def test_no_data_is_an_error(url):
    with pytest.raises(RuntimeError):
        rp.evaluate_retrain(report_fn=report(), db_url=url)


def test_degradation_without_a_same_season_reference_is_ignored(url):
    """First year of production: the check cannot separate season from degradation, so it never triggers a retrain."""
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    results = [decide(url, day(i), "NSW coast", rep={"basis": "all_earlier"}) for i in range(5)]
    assert all(r["action"] == "skip" for r in results)
    assert results[4]["degraded_now"] == [] and results[4]["ignored_unreliable"] == ["NSW coast"]


def test_the_same_check_can_be_made_to_count(url):
    rp.record_training_event("manual", "1", True, data_up_to="2021-01-01", db_url=url)
    results = [decide(url, day(i), "NSW coast", rep={"basis": "all_earlier"}, require_same_season=False)
               for i in range(3)]
    assert results[2]["action"] == "train" and results[2]["reason_code"] == "persistent_degradation"
