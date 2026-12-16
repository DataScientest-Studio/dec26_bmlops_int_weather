"""Read a csv weather file and store data into a databank."""

from pathlib import Path

import pandas as pd
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"


def load_csv_in_db():
    df = pd.read_csv(PATH_DIR_CSV / "weatherAUS.csv")

    # Connect to database (create if not existing)
    with sqlite3.connect(PATH_DIR_DB / "weather.db") as conn:

        # Store data in database
        df.to_sql(
            "weather_observations",
            conn,
            if_exists="fail",
            index=False
        )

    print(f"{len(df)} records successfully imported.")


if __name__ == "__main__":
    load_csv_in_db()
