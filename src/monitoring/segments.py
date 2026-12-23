"""Segmented production monitoring (Track A): the same metrics as the overall summary, per region or location.

A good overall score can hide one climate zone that has collapsed, so every segment is judged on its own.
Status rules (first version, deliberately simple and transparent):
  insufficient_data  fewer than `min_n` matched forecasts: numbers are shown but no judgement is made
  attention          at least one reason below applies
  ok                 otherwise
Reasons:
  no_skill_vs_climatology   Brier skill <= 0: no better than always predicting the segment's own rain frequency
  worse_than_overall        upper end of the 95 % interval of the segment's accuracy is below the overall accuracy
"""
from math import sqrt
from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, text

from src.data.daily_batches import DB_URL
from src.monitoring.prediction_log import LOG_TABLE, ensure_table, metrics_for
from src.monitoring.regions import region_of


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Optional[tuple]:
    """95 % Wilson interval for a proportion (reasonable even for small n)."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def _segment_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    m = metrics_for(df)
    variance = m["base_rate"] * (1 - m["base_rate"])
    m["brier_skill"] = round(1 - m["brier"] / variance, 4) if variance > 0 else None
    m["accuracy_ci95"] = wilson_interval(int(round(m["accuracy"] * m["n"])), m["n"])
    return m


def segment_report(
    by: str = "region",
    since: Optional[str] = None,
    min_n: int = 30,
    forecasts_only: bool = True,
    db_url: str = DB_URL,
) -> Dict[str, Any]:
    if by not in ("region", "location"):
        raise ValueError("by must be 'region' or 'location'")
    ensure_table(db_url)
    df = pd.read_sql(text(f"SELECT * FROM {LOG_TABLE}"), create_engine(db_url))
    if forecasts_only:
        df = df[df["is_forecast"] == 1]
    if since:
        df = df[df["obs_date"] >= since]
    df = df[df["actual"].notna()].dropna(subset=["probability", "prediction", "location"])
    report: Dict[str, Any] = {"by": by, "since": since, "min_n": min_n, "matched": int(len(df)),
                              "overall": None, "segments": []}
    if df.empty:
        return report

    overall = _segment_metrics(df)
    report["overall"] = overall
    df = df.assign(segment=df["location"].map(region_of) if by == "region" else df["location"])

    segments = []
    for name, part in df.groupby("segment"):
        m = _segment_metrics(part)
        reasons = []
        if m["n"] < min_n:
            status = "insufficient_data"
        else:
            if m["brier_skill"] is not None and m["brier_skill"] <= 0:
                reasons.append("no_skill_vs_climatology")
            if m["accuracy_ci95"] and m["accuracy_ci95"][1] < overall["accuracy"]:
                reasons.append("worse_than_overall")
            status = "attention" if reasons else "ok"
        segments.append({"segment": name, "status": status, "reasons": reasons,
                         "share_of_matched": round(m["n"] / len(df), 4), **m})
    order = {"attention": 0, "ok": 1, "insufficient_data": 2}
    segments.sort(key=lambda s: (order[s["status"]], s["accuracy"]))
    report["segments"] = segments
    report["needs_attention"] = [s["segment"] for s in segments if s["status"] == "attention"]
    return report
