"""Seasonal climatology baseline (Track A).

For a station and a date: the frequency of rain-tomorrow on the same time of year (+/- `half_window` days) in all
EARLIER years of the same station. It is the natural "no model" forecast, and it already contains the seasonal
cycle. Comparing the model with it separates "the season is harder" (the baseline gets worse too) from "the model
got worse" (it loses its advantage over the baseline).

Only labels from dates strictly before the predicted date are used, so there is no leakage.
"""
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect, text

from src.data.daily_batches import DB_URL, TABLE_NAME

HALF_WINDOW_DAYS = 15
MIN_COUNT = 30  # fewer matching past observations than this -> no baseline (None)


def _circular_day_distance(doy_a: np.ndarray, doy_b: int) -> np.ndarray:
    diff = np.abs(doy_a - doy_b)
    return np.minimum(diff, 365 - diff)


def climatology_probs(
    pairs: Iterable[Tuple[str, str]],
    db_url: str = DB_URL,
    half_window: int = HALF_WINDOW_DAYS,
    min_count: int = MIN_COUNT,
) -> Dict[Tuple[str, str], Optional[float]]:
    """{(location, obs_date): P(rain tomorrow) from earlier years, or None if there is too little history}."""
    pairs = list(dict.fromkeys(pairs))
    result: Dict[Tuple[str, str], Optional[float]] = {p: None for p in pairs}
    engine = create_engine(db_url)
    if not pairs or not inspect(engine).has_table(TABLE_NAME):
        return result

    hist = pd.read_sql(
        text(f"SELECT location, date, raintomorrow FROM {TABLE_NAME} WHERE raintomorrow IN ('Yes', 'No')"), engine)
    hist["date"] = pd.to_datetime(hist["date"])
    hist["y"] = (hist["raintomorrow"] == "Yes").astype(float)
    hist["doy"] = hist["date"].dt.dayofyear
    by_location = {
        loc: (g["date"].to_numpy(), g["doy"].to_numpy(), g["y"].to_numpy()) for loc, g in hist.groupby("location")
    }
    for location, obs_date in pairs:
        if location not in by_location:
            continue
        dates, doys, ys = by_location[location]
        obs = pd.Timestamp(obs_date)
        mask = (dates < obs.to_datetime64()) & (_circular_day_distance(doys, obs.dayofyear) <= half_window)
        if mask.sum() >= min_count:
            result[(location, obs_date)] = float(ys[mask].mean())
    return result
