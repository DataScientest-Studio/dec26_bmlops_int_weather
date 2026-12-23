import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.data.daily_batches import get_last_date, simulate_next_day_batch


@pytest.fixture()
def sim(tmp_path, full_df):
    """Empty-ish SQLite DB with the first 100 days, plus the full source CSV."""
    from src.data.daily_batches import ingest_batch_df

    db_url = f"sqlite:///{(tmp_path / 'sim.db').as_posix()}"
    source = tmp_path / "source.csv"
    full_df.to_csv(source, index=False)
    dates = sorted(full_df["Date"].unique())
    ingest_batch_df(full_df[full_df["Date"] <= dates[99]], db_url=db_url)
    return db_url, str(source), dates


def _count(db_url):
    with create_engine(db_url).connect() as c:
        return c.execute(text("select count(*) from weather_data")).scalar()


def test_step_continues_after_last_date(sim):
    db_url, source, dates = sim
    res = simulate_next_day_batch(source, db_url)
    assert res["status"] == "ingested"
    assert res["dates"] == [dates[100]]
    assert res["rows_inserted"] == 3  # 3 stations
    assert get_last_date(db_url) == dates[100]


def test_step_days_catches_up(sim):
    db_url, source, dates = sim
    res = simulate_next_day_batch(source, db_url, days=10)
    assert res["dates"] == dates[100:110]
    assert get_last_date(db_url) == dates[109]


def test_runs_to_completion_without_duplicates(sim, full_df):
    db_url, source, _ = sim
    simulate_next_day_batch(source, db_url, days=10_000)
    assert simulate_next_day_batch(source, db_url)["status"] == "complete"
    assert _count(db_url) == len(full_df)


def test_partial_last_day_is_completed(tmp_path, full_df):
    """If the initial load stopped in the middle of a day, the missing rows are added."""
    from src.data.daily_batches import ingest_batch_df

    db_url = f"sqlite:///{(tmp_path / 'p.db').as_posix()}"
    source = tmp_path / "s.csv"
    full_df.to_csv(source, index=False)
    day = sorted(full_df["Date"].unique())[50]
    part = full_df[(full_df["Date"] < day) | ((full_df["Date"] == day) & (full_df["Location"] == "Sydney"))]
    ingest_batch_df(part, db_url=db_url)
    res = simulate_next_day_batch(str(source), db_url)
    assert res["rows_inserted"] == 2 + 3  # 2 missing rows of `day` + next full day


def test_requires_initial_data(tmp_path, full_df):
    source = tmp_path / "s.csv"
    full_df.to_csv(source, index=False)
    with pytest.raises(RuntimeError):
        simulate_next_day_batch(str(source), f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")


def test_load_csv_lowercases_columns(loaded_db):
    import sqlite3
    from src.config import PATH_DIR_DB, NAME_DB

    with sqlite3.connect(PATH_DIR_DB / f"{NAME_DB}.db") as conn:
        cols = [r[1] for r in conn.execute("pragma table_info(weather_data)")]
    assert "raintomorrow" in cols and "date" in cols and "RainTomorrow" not in cols
