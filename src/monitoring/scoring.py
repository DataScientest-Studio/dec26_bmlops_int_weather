"""Score newly ingested rows with the current champion and log the predictions (Track A).

Used by the daily DAG: after a day is ingested, but BEFORE the model is retrained on it, the champion
predicts that day's rows. The predictions are logged as genuine forecasts (`data_last_date` = the newest date
known before the ingest), then matched with the labels.
"""
from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, inspect, text

from src.data.daily_batches import DB_URL, TABLE_NAME, get_last_date
from src.monitoring.prediction_log import LOG_TABLE, ensure_table, log_predictions

SCORING_SOURCE = "scoring"


def score_new_rows(after_date: Optional[str] = None, max_rows: int = 5000, db_url: str = DB_URL) -> Dict[str, Any]:
    """Predict rows with date > after_date (default: only the newest day in the database)."""
    from src.models.predict_model import load_champion_or_local_model, predict_rain

    engine = create_engine(db_url)
    last = get_last_date(db_url)
    if last is None or not inspect(engine).has_table(TABLE_NAME):
        raise RuntimeError("No observations in the database yet.")
    if after_date is None:
        after_date = (pd.Timestamp(last) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        load_champion_or_local_model(force_reload=False)
    except FileNotFoundError:   # fresh deployment: nothing to predict with until the first training
        return {"scored": 0, "after_date": after_date, "note": "no model available yet - nothing scored"}

    ensure_table(db_url)
    rows = pd.read_sql(
        text(f"SELECT * FROM {TABLE_NAME} WHERE date > :d ORDER BY date, location LIMIT :n"),
        engine, params={"d": after_date, "n": int(max_rows)},
    )
    already = pd.read_sql(
        text(f"SELECT obs_date, location FROM {LOG_TABLE} WHERE source = :s"), engine, params={"s": SCORING_SOURCE})
    if len(rows) and len(already):
        done = set(zip(already["obs_date"], already["location"]))
        rows = rows[[(d, loc) not in done for d, loc in zip(rows["date"], rows["location"])]]
    if rows.empty:
        return {"scored": 0, "after_date": after_date, "note": "nothing new to score"}

    features = rows.drop(columns=["raintomorrow"], errors="ignore")
    records = features.astype(object).where(features.notna(), None).to_dict("records")
    output = predict_rain(records=records, return_probabilities=True)
    _, model_source = load_champion_or_local_model(force_reload=False)

    log_predictions(
        obs_dates=list(rows["date"]),
        locations=list(rows["location"]),
        probabilities=list(output["probabilities"]),
        predictions=list(output["predictions"]),
        model_source=model_source,
        source=SCORING_SOURCE,
        data_last_date=after_date,
        db_url=db_url,
    )
    return {
        "scored": int(len(rows)),
        "after_date": after_date,
        "dates": [str(rows["date"].min()), str(rows["date"].max())],
        "model_source": model_source,
    }
