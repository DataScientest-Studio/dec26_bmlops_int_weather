import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from sqlalchemy import bindparam, create_engine, inspect, text

DB_URL = os.getenv("DATABASE_URL", "sqlite:///data/weather.db")
TABLE_NAME = "weather_data"
BATCH_DIR = Path("data/daily_batches")
STATE_FILE = Path("data/daily_batches/.simulation_state.json")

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


def split_csv_into_daily_batches(
    csv_path: str = "data/raw/weatherAUS.csv",
    output_dir: str = str(BATCH_DIR),
    max_days: Optional[int] = None,
) -> List[Path]:
    """Split historical weather CSV into per-day CSV files sorted chronologically."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)
    if "date" not in df.columns:
        raise ValueError("Expected a 'date' column in the input CSV.")

    df = df.sort_values("date")
    unique_days = sorted(df["date"].dropna().unique())
    if max_days is not None:
        unique_days = unique_days[:max_days]

    created_files: List[Path] = []
    for day_str in unique_days:
        day_df = df[df["date"] == day_str]
        file_path = out_path / f"weather_{day_str}.csv"
        day_df.to_csv(file_path, index=False)
        created_files.append(file_path)

    return created_files


def _load_state(state_file: Path = STATE_FILE) -> Dict[str, List[str]]:
    if state_file.exists():
        return json.loads(state_file.read_text(encoding="utf-8"))
    return {"ingested_files": []}


def _save_state(state: Dict[str, List[str]], state_file: Path = STATE_FILE) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")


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


def simulate_next_day_batch(
    batch_dir: str = str(BATCH_DIR),
    db_url: str = DB_URL,
    state_file: str = str(STATE_FILE),
) -> Dict[str, object]:
    """Ingest the next uningested daily CSV file to simulate a new day arriving."""
    files = sorted(Path(batch_dir).glob("weather_*.csv"))
    if not files:
        raise FileNotFoundError(f"No daily batch files found in '{batch_dir}'. Run split first.")

    state_path = Path(state_file)
    state = _load_state(state_path)
    seen = set(state.get("ingested_files", []))

    next_file = next((f for f in files if f.name not in seen), None)
    if next_file is None:
        return {"status": "complete", "message": "All daily batch files have already been simulated."}

    batch_df = pd.read_csv(next_file)
    inserted_rows = ingest_batch_df(batch_df, db_url=db_url)

    state["ingested_files"].append(next_file.name)
    _save_state(state, state_path)

    return {
        "status": "ingested",
        "batch_file": next_file.name,
        "rows_in_batch": len(batch_df),
        "rows_inserted": inserted_rows,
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
    parser = argparse.ArgumentParser(description="Daily batch simulation utilities for weather dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    split_p = subparsers.add_parser("split", help="Split raw CSV into daily batch CSV files.")
    split_p.add_argument("--csv-path", default="data/raw/weatherAUS.csv")
    split_p.add_argument("--output-dir", default=str(BATCH_DIR))
    split_p.add_argument("--max-days", type=int, default=30)

    step_p = subparsers.add_parser("step", help="Simulate the next day batch arriving into the DB.")
    step_p.add_argument("--batch-dir", default=str(BATCH_DIR))
    step_p.add_argument("--db-url", default=DB_URL)

    live_p = subparsers.add_parser("fetch-recent", help="Fetch a recent day from Open-Meteo and ingest it.")
    live_p.add_argument("--days-ago", type=int, default=1)
    live_p.add_argument("--db-url", default=DB_URL)

    args = parser.parse_args()
    if args.command == "split":
        files = split_csv_into_daily_batches(args.csv_path, args.output_dir, args.max_days)
        print(f"Created {len(files)} daily batch files in '{args.output_dir}'.")
    elif args.command == "step":
        result = simulate_next_day_batch(args.batch_dir, args.db_url)
        print(result)
    elif args.command == "fetch-recent":
        df = fetch_open_meteo_recent_batch(days_ago=args.days_ago)
        inserted = ingest_batch_df(df, db_url=args.db_url)
        print(f"Fetched {len(df)} station rows; inserted {inserted} new rows into '{TABLE_NAME}'.")


if __name__ == "__main__":
    main()
