import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from sqlalchemy import bindparam, create_engine, inspect, text

from src.config import NAME_DB, PATH_DIR_CSV, PATH_DIR_DB

# Same absolute database file the API and training read (independent of the working directory)
DB_URL = os.getenv("DATABASE_URL", f"sqlite:///{(PATH_DIR_DB / (NAME_DB + '.db')).as_posix()}")
TABLE_NAME = "weather_data"
SIMULATION_SOURCE_CSV = Path(os.getenv("SIMULATION_SOURCE_CSV", str(PATH_DIR_CSV / "weatherAUS.csv")))

# Sample Australian station coordinates for optional Open-Meteo live/recent batch pulls
AU_STATIONS: Dict[str, tuple] = {
    "Sydney": (-33.8688, 151.2093),
    "Melbourne": (-37.8136, 144.9631),
    "Brisbane": (-27.4698, 153.0251),
    "Perth": (-31.9505, 115.8605),
    "Adelaide": (-34.9285, 138.6007),
    "Canberra": (-35.2809, 149.1300),
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


def _filter_existing_rows(df: pd.DataFrame, engine, table_name: str = TABLE_NAME) -> pd.DataFrame:
    """Avoid inserting duplicate (date, location) rows when replaying batches."""
    inspector = inspect(engine)
    if not inspector.has_table(table_name):
        return df

    existing_cols = {col["name"].lower() for col in inspector.get_columns(table_name)}
    if "date" in df.columns and "location" in df.columns and {"date", "location"}.issubset(existing_cols):
        date_list = [str(d) for d in df["date"].dropna().unique().tolist()]
        if date_list:
            query = (
                text(f"SELECT date, location FROM {table_name} WHERE date IN :dates")
                .bindparams(bindparam("dates", expanding=True))
            )
            existing = pd.read_sql(query, engine, params={"dates": date_list})
            if not existing.empty:
                existing["date"] = pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d")
                existing_pairs = set(zip(existing["date"], existing["location"].astype(str)))
                keep_mask = [
                    (r["date"], str(r["location"])) not in existing_pairs
                    for _, r in df.iterrows()
                ]
                df = df[keep_mask]

    # Align DataFrame columns to existing table columns if table already exists
    aligned_cols = [c for c in df.columns if c in existing_cols]
    return df[aligned_cols]


def ingest_batch_df(batch_df: pd.DataFrame, db_url: str = DB_URL, table_name: str = TABLE_NAME) -> int:
    """Normalize and append a batch DataFrame into the SQLite/SQL weather table."""
    engine = create_engine(db_url)
    df = _normalize_columns(batch_df)
    df = _filter_existing_rows(df, engine, table_name=table_name)
    if df.empty:
        return 0
    df.to_sql(table_name, engine, if_exists="append", index=False)
    return len(df)


def get_last_date(db_url: str = DB_URL, table_name: str = TABLE_NAME) -> Optional[str]:
    """Latest observation date (YYYY-MM-DD) currently stored, or None if the table is empty/missing."""
    engine = create_engine(db_url)
    if not inspect(engine).has_table(table_name):
        return None
    with engine.connect() as conn:
        value = conn.execute(text(f"SELECT MAX(date) FROM {table_name}")).scalar()
    return None if value is None else str(value)[:10]


def simulate_next_day_batch(
    source_csv: Optional[str] = None,
    db_url: str = DB_URL,
    days: int = 1,
) -> Dict[str, object]:
    """Simulate new days arriving: ingest the next `days` calendar days AFTER the latest date in the DB.

    The position is read from the database itself (no state file), so it is stateless and
    safe to re-run: every call continues where the data stops.
    """
    source = Path(source_csv) if source_csv else SIMULATION_SOURCE_CSV
    if not source.exists():
        raise FileNotFoundError(f"Simulation source CSV not found: '{source}'.")

    last_date = get_last_date(db_url)
    if last_date is None:
        raise RuntimeError("No data in the database yet. Load the initial data first (python -m src.data.make_dataset).")

    df = _normalize_columns(pd.read_csv(source))
    future_days = sorted(d for d in df["date"].dropna().unique() if d > last_date)
    if not future_days:
        return {"status": "complete", "last_date": last_date, "message": "No later dates left in the source CSV."}

    chosen = future_days[: max(1, days)]
    # Also re-offer the last stored date: the initial load can end in the middle of a day,
    # and rows already stored are skipped by the (date, location) duplicate filter.
    batch_df = df[df["date"].isin(chosen + [last_date])]
    inserted_rows = ingest_batch_df(batch_df, db_url=db_url)

    return {
        "status": "ingested",
        "dates": chosen,
        "previous_last_date": last_date,
        "new_last_date": chosen[-1],
        "rows_in_batch": len(batch_df),
        "rows_inserted": inserted_rows,
        "days_remaining": len(future_days) - len(chosen),
    }


def fetch_open_meteo_recent_batch(
    days_ago: int = 1,
    stations: Optional[Dict[str, tuple]] = None,
) -> pd.DataFrame:
    """Fetch a single recent day of weather data from Open-Meteo for simulated live ingestion."""
    target_stations = stations or AU_STATIONS
    target_date = (pd.Timestamp.now(tz="Australia/Sydney") - pd.Timedelta(days=days_ago)).strftime("%Y-%m-%d")

    rows: List[Dict[str, object]] = []
    for loc_name, (lat, lon) in target_stations.items():
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": target_date,
            "end_date": target_date,
            "timezone": "Australia/Sydney",
            "daily": [
                "temperature_2m_min",
                "temperature_2m_max",
                "precipitation_sum",
                "wind_gusts_10m_max",
            ],
        }
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})

        precip = (daily.get("precipitation_sum") or [np.nan])[0]
        rows.append(
            {
                "date": target_date,
                "location": loc_name,
                "mintemp": (daily.get("temperature_2m_min") or [np.nan])[0],
                "maxtemp": (daily.get("temperature_2m_max") or [np.nan])[0],
                "rainfall": precip,
                "windgustspeed": (daily.get("wind_gusts_10m_max") or [np.nan])[0],
                "raintoday": "Yes" if (precip is not None and pd.notna(precip) and precip >= 1.0) else "No",
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily data simulation utilities for the weather dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    step_p = subparsers.add_parser("step", help="Simulate the next day(s) arriving into the DB.")
    step_p.add_argument("--source-csv", default=str(SIMULATION_SOURCE_CSV))
    step_p.add_argument("--days", type=int, default=1, help="How many days to ingest (catch-up).")
    step_p.add_argument("--db-url", default=DB_URL)

    live_p = subparsers.add_parser("fetch-recent", help="Fetch a recent day from Open-Meteo and ingest it.")
    live_p.add_argument("--days-ago", type=int, default=1)
    live_p.add_argument("--db-url", default=DB_URL)

    args = parser.parse_args()
    if args.command == "step":
        print(simulate_next_day_batch(args.source_csv, args.db_url, args.days))
    elif args.command == "fetch-recent":
        df = fetch_open_meteo_recent_batch(days_ago=args.days_ago)
        inserted = ingest_batch_df(df, db_url=args.db_url)
        print(f"Fetched {len(df)} station rows; inserted {inserted} new rows into '{TABLE_NAME}'.")


if __name__ == "__main__":
    main()
