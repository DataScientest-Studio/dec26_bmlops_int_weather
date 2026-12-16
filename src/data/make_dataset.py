"""Read a csv weather file and store data into a databank."""

from pathlib import Path

import pandas as pd
import sqlite3
from contextlib import closing

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"


def load_csv_in_db(csv_file):
    df = pd.read_csv(PATH_DIR_CSV / csv_file)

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

    # Remove duplicates within the new dataset
    df = df.drop_duplicates(subset=["Date", "Location"])

    with sqlite3.connect(PATH_DIR_DB / "weather.db") as conn:

        # Load existing keys from database
        df_existing = pd.read_sql_query(
            "SELECT Date, Location FROM weather_observations",
            conn
        )

        # Identify new observations and creates a new column named _merge
        df = df.merge(
            df_existing,
            on=["Date", "Location"],
            how="left",
            indicator=True
        )

        # Keep only observations not yet stored and delete column _merge
        df = df[df["_merge"] == "left_only"].drop(columns="_merge")

        # Store new observations
        df.to_sql(
            "weather_observations",
            conn,
            if_exists="append",
            index=False
        )


if __name__ == "__main__":
    #Initial load of csv into db
    csv_file = "weatherAUS_part_1.csv"
    load_csv_in_db(csv_file)
