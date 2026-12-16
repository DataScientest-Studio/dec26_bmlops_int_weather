"""Read a csv weather file and store data into a databank."""

from pathlib import Path

import pandas as pd
import sqlite3
from contextlib import closing

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"


def load_csv_in_db():
    df = pd.read_csv(PATH_DIR_CSV / "weatherAUS.csv")

    PATH_DIR_DB.mkdir(parents=True, exist_ok=True)

    # Connect to database (create if not existing)
    with sqlite3.connect(PATH_DIR_DB / "weather.db") as conn:

        # Store data in database
        df.to_sql(
            "weather_observations",
            conn,
            if_exists="fail",
            index=False
        )

    # Create unique index to prevent duplicate observations
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_weather_unique
        ON weather_observations (Date, Location)
    """)

    print(f"{len(df)} records successfully imported.")


def append_data(df):
    """Insert new observations and skip duplicates."""

    df = df.copy()

    # Check that key columns contain no missing values
    if df[["Date", "Location"]].isna().any().any():
        raise ValueError("Date and Location must not be missing.")

    # Ensure consistent date format
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    # Convert missing values to None for SQLite
    df = df.astype(object).where(pd.notna(df), None)

    # Prepare SQL statement
    columns = ", ".join(
        '"' + col.replace('"', '""') + '"'
        for col in df.columns
    )
    placeholders = ", ".join(["?"] * len(df.columns))

    query = f"""
        INSERT INTO weather_observations ({columns})
        VALUES ({placeholders})
        ON CONFLICT(Date, Location) DO NOTHING
    """
    # Insert observations
    with closing(sqlite3.connect(PATH_DIR_DB)) as conn, conn:
        cursor = conn.executemany(
            query,
            df.itertuples(index=False, name=None)
        )


if __name__ == "__main__":
    load_csv_in_db()
