"""Expected seasonal variation vs real degradation (Track A).

Raw accuracy or Brier score moves with the season (some months are simply harder), and so does the rain frequency
itself, so a threshold on them raises false alarms. We measure the model against the seasonal climatology baseline
(see climatology.py) with the Brier skill score:

    skill = 1 - Brier(model) / Brier(climatology)        (1 = perfect, 0 = no better than the baseline)

The baseline gets harder or easier with the season exactly as the model does, and the ratio does not depend on how
often it rains, so the skill is (roughly) season-free. Real degradation is a significant drop of the recent skill.

Per segment: recent window (last `recent_days`) vs a reference window. Significance comes from a bootstrap over DAYS
(a day is the unit of independent evidence; the stations of one day are strongly correlated).

Reference window: the SAME time of year (+/- 30 days) in earlier years of production history when there are enough
days (`same_season_earlier_years`). In the first year there is no earlier season, so it falls back to all earlier days
(`all_earlier`), which is less reliable because the skill itself varies with the season; the report says which basis
was used.

Status:
  insufficient_data    not enough days in the recent or the reference window
  degraded             skill fell by at least `min_effect` and z <= -z_crit            -> real degradation
  seasonal_variation   raw Brier got significantly worse (>= `min_raw_effect`) but the skill did not
                       -> explained by the season, no action on the model
  improved             skill rose by at least `min_effect` and z >= z_crit
  stable               otherwise

A z threshold of 2 still gives some false alarms per check, so a retraining rule built on this report should require
the status to persist, not react to a single day.
"""
from math import erfc, sqrt
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from src.data.daily_batches import DB_URL
from src.monitoring.prediction_log import LOG_TABLE, ensure_table
from src.monitoring.regions import region_of

SEASON_HALF_WINDOW = 30      # days around the recent window's time of year
SEASON_GAP_DAYS = 180        # reference days must be at least this far before the recent window
BOOTSTRAPS = 500


def _daily(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("obs_date").agg(bm=("b_model", "sum"), bc=("b_clim", "sum"), n=("b_model", "size"),
                                      hits=("hit", "sum"))


def _skill(bm: np.ndarray, bc: np.ndarray) -> np.ndarray:
    return 1 - bm.sum(axis=-1) / bc.sum(axis=-1)


def _window_stats(daily: pd.DataFrame) -> Dict[str, Any]:
    n = int(daily["n"].sum())
    return {
        "n_days": int(len(daily)), "n": n,
        "skill": round(float(_skill(daily["bm"].to_numpy(), daily["bc"].to_numpy())), 4),
        "model_brier": round(float(daily["bm"].sum() / n), 4),
        "climatology_brier": round(float(daily["bc"].sum() / n), 4),
        "accuracy": round(float(daily["hits"].sum() / n), 4),
    }


def _bootstrap_sd_of_skill_change(recent: pd.DataFrame, reference: pd.DataFrame, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)

    def draw(d: pd.DataFrame) -> np.ndarray:
        idx = rng.integers(0, len(d), size=(BOOTSTRAPS, len(d)))
        return _skill(d["bm"].to_numpy()[idx], d["bc"].to_numpy()[idx])

    return float(np.std(draw(recent) - draw(reference), ddof=1))


def _welch_z(a: np.ndarray, b: np.ndarray) -> float:
    se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    diff = a.mean() - b.mean()
    if se == 0:
        return 0.0 if diff == 0 else float(np.sign(diff) * np.inf)
    return float(diff / se)


def _reference_rows(dates: pd.Series, cut: pd.Timestamp, anchor: pd.Timestamp, ref_min_days: int, same_season: bool):
    older = dates <= cut
    if same_season:
        centre = (cut + (anchor - cut) / 2).dayofyear
        diff = (dates.dt.dayofyear - centre).abs()
        near = np.minimum(diff, 365 - diff) <= SEASON_HALF_WINDOW
        seasonal = (dates <= cut - pd.Timedelta(days=SEASON_GAP_DAYS)) & near
        if dates[seasonal].nunique() >= ref_min_days:
            return seasonal, "same_season_earlier_years"
    return older, "all_earlier"


def _compare(df: pd.DataFrame, cut: pd.Timestamp, anchor: pd.Timestamp, min_days: int, ref_min_days: int,
             z_crit: float, min_effect: float, min_raw_effect: float, same_season: bool) -> Dict[str, Any]:
    dates = pd.to_datetime(df["obs_date"])
    ref_mask, basis = _reference_rows(dates, cut, anchor, ref_min_days, same_season)
    out: Dict[str, Any] = {"status": "insufficient_data", "reference_basis": basis, "recent": None,
                           "reference": None, "skill_change": None, "z": None, "p_value": None,
                           "raw_brier_change": None}
    if not (dates > cut).any() or not ref_mask.any():
        return out
    recent, reference = _daily(df[dates > cut]), _daily(df[ref_mask])
    out["recent"], out["reference"] = _window_stats(recent), _window_stats(reference)
    if len(recent) < min_days or len(reference) < ref_min_days:
        return out

    change = out["recent"]["skill"] - out["reference"]["skill"]
    sd = _bootstrap_sd_of_skill_change(recent, reference)
    z = change / sd if sd > 0 else (0.0 if change == 0 else float(np.sign(change) * np.inf))
    raw_change = out["recent"]["model_brier"] - out["reference"]["model_brier"]
    z_raw = _welch_z((recent["bm"] / recent["n"]).to_numpy(), (reference["bm"] / reference["n"]).to_numpy())
    out.update(skill_change=round(change, 4), raw_brier_change=round(raw_change, 4),
               z=None if np.isinf(z) else round(z, 2), p_value=round(erfc(abs(z) / sqrt(2)), 4))
    if change <= -min_effect and z <= -z_crit:
        out["status"] = "degraded"
    elif raw_change >= min_raw_effect and z_raw >= z_crit:
        out["status"] = "seasonal_variation"
    elif change >= min_effect and z >= z_crit:
        out["status"] = "improved"
    else:
        out["status"] = "stable"
    return out


def degradation_report(
    by: str = "region",
    recent_days: int = 30,
    until: Optional[str] = None,
    min_days: int = 10,
    ref_min_days: int = 20,
    z_crit: float = 2.0,
    min_effect: float = 0.05,
    min_raw_effect: float = 0.01,
    same_season: bool = True,
    forecasts_only: bool = True,
    db_url: str = DB_URL,
) -> Dict[str, Any]:
    if by not in ("region", "location"):
        raise ValueError("by must be 'region' or 'location'")
    ensure_table(db_url)
    df = pd.read_sql(text(f"SELECT * FROM {LOG_TABLE}"), create_engine(db_url))
    if forecasts_only:
        df = df[df["is_forecast"] == 1]
    total_matched = int(df["actual"].notna().sum())
    df = df[df["actual"].notna() & df["clim_prob"].notna()].dropna(subset=["probability", "prediction", "location"])
    report: Dict[str, Any] = {
        "by": by, "recent_days": recent_days, "until": until, "same_season": same_season, "matched": total_matched,
        "with_baseline": int(len(df)), "overall": None, "segments": [], "degraded": [],
    }
    if until:
        df = df[df["obs_date"] <= until]
    if df.empty:
        return report

    y = df["actual"].astype(float)
    df = df.assign(
        b_model=(df["probability"] - y) ** 2,
        b_clim=(df["clim_prob"] - y) ** 2,
        hit=(df["prediction"].astype(int) == y.astype(int)).astype(float),
        segment=df["location"].map(region_of) if by == "region" else df["location"],
    )
    anchor = pd.to_datetime(df["obs_date"]).max()
    cut = anchor - pd.Timedelta(days=recent_days)
    report["window"] = {"anchor": anchor.strftime("%Y-%m-%d"), "recent_after": cut.strftime("%Y-%m-%d")}

    args = (cut, anchor, min_days, ref_min_days, z_crit, min_effect, min_raw_effect, same_season)
    report["overall"] = _compare(df, *args)
    segments = [{"segment": name, **_compare(part, *args)} for name, part in df.groupby("segment")]
    order = {"degraded": 0, "seasonal_variation": 1, "stable": 2, "improved": 3, "insufficient_data": 4}
    segments.sort(key=lambda s: (order[s["status"]], s["segment"]))
    report["segments"] = segments
    report["degraded"] = [s["segment"] for s in segments if s["status"] == "degraded"]
    return report
