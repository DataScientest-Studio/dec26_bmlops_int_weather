"""Monitoring endpoints (Track A). Add new /monitoring/* routes here, not in main.py."""
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from sqlalchemy import create_engine, inspect, text

from src.data import daily_batches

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
