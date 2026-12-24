"""Monitoring endpoints (Track A). Add new /monitoring/* routes here, not in main.py."""
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, inspect, text

from src.data import daily_batches
from src.monitoring import prediction_log
from src.monitoring.degradation import degradation_report
from src.monitoring.retrain_policy import decision_history, evaluate_retrain
from src.monitoring.scoring import score_new_rows
from src.monitoring.segments import segment_report

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])


@router.get("/data-status", summary="Freshness and size of the observation database")
def data_status() -> Dict[str, Any]:
    engine = create_engine(daily_batches.DB_URL)
    if not inspect(engine).has_table(daily_batches.TABLE_NAME):
        raise HTTPException(status_code=404, detail="No observations loaded yet.")
    with engine.connect() as conn:
        row = conn.execute(text(
            f"SELECT COUNT(*), MIN(date), MAX(date), COUNT(DISTINCT location) FROM {daily_batches.TABLE_NAME}"
        )).one()
    return {"rows": row[0], "first_date": str(row[1])[:10], "last_date": str(row[2])[:10], "locations": row[3]}


class ScoreRequest(BaseModel):
    after_date: Optional[str] = Field(
        default=None, description="Score rows with date > after_date (default: only the newest day in the database)")
    max_rows: int = Field(default=5000, ge=1, le=100000)


@router.post("/score-new-rows", summary="Predict newly ingested rows with the champion and log them")
def score_rows(payload: Optional[ScoreRequest] = None) -> Dict[str, Any]:
    params = payload or ScoreRequest()
    try:
        return score_new_rows(after_date=params.after_date, max_rows=params.max_rows)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")


@router.post("/match-outcomes", summary="Attach actual outcomes to logged predictions")
def match() -> Dict[str, int]:
    return prediction_log.match_outcomes()


@router.get("/prediction-log/summary", summary="Production metrics from matched predictions")
def log_summary(include_backfill: bool = False) -> Dict[str, Any]:
    return prediction_log.summary(forecasts_only=not include_backfill)


@router.get("/prediction-log/segments", summary="Production metrics per region (or per location)")
def log_segments(
    by: Literal["region", "location"] = "region",
    since: Optional[str] = None,
    min_n: int = 30,
    include_backfill: bool = False,
) -> Dict[str, Any]:
    return segment_report(by=by, since=since, min_n=min_n, forecasts_only=not include_backfill)


@router.get("/prediction-log/degradation", summary="Real degradation vs expected seasonal variation")
def log_degradation(
    by: Literal["region", "location"] = "region",
    recent_days: int = 30,
    until: Optional[str] = None,
    min_days: int = 10,
    z_crit: float = 2.0,
    min_effect: float = 0.05,
    min_raw_effect: float = 0.01,
    same_season: bool = True,
    include_backfill: bool = False,
) -> Dict[str, Any]:
    return degradation_report(by=by, recent_days=recent_days, until=until, min_days=min_days, z_crit=z_crit,
                              min_effect=min_effect,
                              min_raw_effect=min_raw_effect, same_season=same_season, forecasts_only=not include_backfill)


class RetrainRequest(BaseModel):
    consecutive_checks: Optional[int] = Field(default=None, ge=1, le=30, description="default 3")
    min_gap_days: Optional[int] = Field(default=None, ge=0, le=365, description="default 14")
    fallback_days: Optional[int] = Field(default=None, ge=1, le=3650, description="default 90")
    require_same_season: Optional[bool] = Field(
        default=None, description="count only degradation measured against the same season of earlier years (default true)")
    dry_run: bool = Field(default=False, description="evaluate without recording the decision")


@router.post("/retrain-decision", summary="Decide whether to retrain today (and record why)")
def retrain_decision(payload: Optional[RetrainRequest] = None) -> Dict[str, Any]:
    params = payload or RetrainRequest()
    try:
        return evaluate_retrain(consecutive_checks=params.consecutive_checks, min_gap_days=params.min_gap_days,
                                fallback_days=params.fallback_days,
                                require_same_season=params.require_same_season, dry_run=params.dry_run)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/retrain-decisions", summary="History of retraining decisions and trainings")
def retrain_history(limit: int = 100) -> Dict[str, Any]:
    return decision_history(limit=limit)
