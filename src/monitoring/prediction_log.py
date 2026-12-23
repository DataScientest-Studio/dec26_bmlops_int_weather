"""Prediction log and outcome matching (Track A).

Every prediction is stored with the model version that made it. When the observation for the same
(date, location) arrives in `weather_data` with its RainTomorrow label, `match_outcomes` attaches the actual
outcome, so production performance can be measured.

`is_forecast` marks predictions made BEFORE the label was in the database (obs_date later than the newest
date stored at prediction time). Only those count as genuine production results; predictions for dates that
were already labelled (backfills, demos) are logged but excluded from the default metrics.
"""
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sqlalchemy import create_engine, inspect, text

from src.data.daily_batches import DB_URL, TABLE_NAME, get_last_date

LOG_TABLE = "prediction_log"

_DDL = [
    f"""CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        logged_at TEXT NOT NULL,
        source TEXT NOT NULL,
        model_version TEXT,
        model_source TEXT,
        obs_date TEXT,
        location TEXT,
        probability REAL,
        prediction INTEGER,
        data_last_date TEXT,
        is_forecast INTEGER NOT NULL DEFAULT 0,
        actual INTEGER,
        matched_at TEXT,
        clim_prob REAL
    )""",
    f"CREATE INDEX IF NOT EXISTS ix_{LOG_TABLE}_key ON {LOG_TABLE} (location, obs_date)",
    f"CREATE INDEX IF NOT EXISTS ix_{LOG_TABLE}_actual ON {LOG_TABLE} (actual)",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm_date(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        return pd.to_datetime(value).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return None


def model_version_from_source(model_source: Optional[str]) -> Optional[str]:
    """'mlflow:name@champion (v3)' -> '3'."""
    import re

    match = re.search(r"\(v(\d+)\)", model_source or "")
    return match.group(1) if match else None


def ensure_table(db_url: str = DB_URL) -> None:
    engine = create_engine(db_url)
    with engine.begin() as conn:
        for statement in _DDL:
            conn.execute(text(statement))
        columns = {row[1] for row in conn.execute(text(f"PRAGMA table_info({LOG_TABLE})"))}
        if "clim_prob" not in columns:  # table created by an earlier version
            conn.execute(text(f"ALTER TABLE {LOG_TABLE} ADD COLUMN clim_prob REAL"))


def log_predictions(
    obs_dates: Sequence[Any],
    locations: Sequence[Optional[str]],
    probabilities: Sequence[Optional[float]],
    predictions: Sequence[Any],
    model_source: Optional[str],
    source: str = "api",
    data_last_date: Optional[str] = None,
    db_url: str = DB_URL,
) -> int:
    """Append predictions to the log. `data_last_date` defaults to the newest date currently in the database."""
    n = len(predictions)
    if not (len(obs_dates) == len(locations) == len(probabilities) == n):
        raise ValueError("obs_dates, locations, probabilities and predictions must have the same length")
    if n == 0:
        return 0
    ensure_table(db_url)
    last = _norm_date(data_last_date) if data_last_date else get_last_date(db_url)

    dates = [_norm_date(d) for d in obs_dates]
    frame = pd.DataFrame({
        "logged_at": _now(),
        "source": source,
        "model_version": model_version_from_source(model_source),
        "model_source": model_source,
        "obs_date": dates,
        "location": list(locations),
        "probability": [None if p is None else float(p) for p in probabilities],
        "prediction": [None if p is None else int(bool(p)) for p in predictions],
        "data_last_date": last,
        "is_forecast": [int(d is not None and (last is None or d > last)) for d in dates],
    })
    frame.to_sql(LOG_TABLE, create_engine(db_url), if_exists="append", index=False)
    return n


def match_outcomes(db_url: str = DB_URL) -> Dict[str, int]:
    """Fill `actual` for logged predictions whose labelled observation is now in the database."""
    ensure_table(db_url)
    engine = create_engine(db_url)
    matched = 0
    if inspect(engine).has_table(TABLE_NAME):
        key = f"w.date = {LOG_TABLE}.obs_date AND w.location = {LOG_TABLE}.location AND w.raintomorrow IN ('Yes', 'No')"
        with engine.begin() as conn:
            result = conn.execute(text(f"""
                UPDATE {LOG_TABLE}
                SET actual = (SELECT CASE w.raintomorrow WHEN 'Yes' THEN 1 ELSE 0 END
                              FROM {TABLE_NAME} w WHERE {key} LIMIT 1),
                    matched_at = :now
                WHERE actual IS NULL AND obs_date IS NOT NULL
                  AND EXISTS (SELECT 1 FROM {TABLE_NAME} w WHERE {key})
            """), {"now": _now()})
            matched = result.rowcount
    filled = fill_climatology(db_url)
    with engine.connect() as conn:
        pending = conn.execute(text(
            f"SELECT COUNT(*) FROM {LOG_TABLE} WHERE actual IS NULL AND obs_date IS NOT NULL")).scalar()
    return {"newly_matched": int(matched), "still_pending": int(pending), "climatology_filled": filled}


def fill_climatology(db_url: str = DB_URL) -> int:
    """Store the seasonal-climatology probability for matched predictions (computed from earlier dates only)."""
    from src.monitoring.climatology import climatology_probs

    engine = create_engine(db_url)
    todo = pd.read_sql(text(
        f"SELECT id, location, obs_date FROM {LOG_TABLE} WHERE actual IS NOT NULL AND clim_prob IS NULL"), engine)
    if todo.empty:
        return 0
    probs = climatology_probs(zip(todo["location"], todo["obs_date"]), db_url)
    updates = [{"i": int(r.id), "c": probs[(r.location, r.obs_date)]} for r in todo.itertuples()
               if probs[(r.location, r.obs_date)] is not None]
    with engine.begin() as conn:
        for chunk_start in range(0, len(updates), 500):
            conn.execute(text(f"UPDATE {LOG_TABLE} SET clim_prob = :c WHERE id = :i"), updates[chunk_start:chunk_start + 500])
    return len(updates)


def metrics_for(df: pd.DataFrame) -> Dict[str, Any]:
    y = df["actual"].astype(int)
    out: Dict[str, Any] = {
        "n": int(len(df)),
        "accuracy": round(float((df["prediction"].astype(int) == y).mean()), 4),
        "brier": round(float(((df["probability"] - y) ** 2).mean()), 4),
        "base_rate": round(float(y.mean()), 4),
        "predicted_rain_rate": round(float(df["prediction"].astype(int).mean()), 4),
        "roc_auc": None,
    }
    if y.nunique() == 2:
        out["roc_auc"] = round(float(roc_auc_score(y, df["probability"])), 4)
    return out


def summary(db_url: str = DB_URL, forecasts_only: bool = True) -> Dict[str, Any]:
    """Counts and production metrics (matched predictions only), overall and by model version."""
    ensure_table(db_url)
    df = pd.read_sql(text(f"SELECT * FROM {LOG_TABLE}"), create_engine(db_url))
    if forecasts_only:
        df = df[df["is_forecast"] == 1]
    matched = df[df["actual"].notna()].dropna(subset=["probability", "prediction"])
    result: Dict[str, Any] = {
        "forecasts_only": forecasts_only,
        "logged": int(len(df)),
        "matched": int(len(matched)),
        "pending": int((df["actual"].isna() & df["obs_date"].notna()).sum()),
        "without_date": int(df["obs_date"].isna().sum()),
        "metrics": metrics_for(matched) if len(matched) else None,
        "by_model_version": {},
    }
    for version, part in matched.groupby(matched["model_version"].fillna("local")):
        result["by_model_version"][str(version)] = metrics_for(part)
    return result
