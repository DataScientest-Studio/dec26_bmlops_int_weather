"""Read a csv weather file and store data into a databank."""

import pandas as pd
import sqlite3

PATH_CSV = "src/data/raw/weatherAUS.csv"


df = pd.read_csv(PATH_CSV)

# Connect to database (create if not existing)
with sqlite3.connect("weather.db") as conn:

    # Store data in database
    df.to_sql(
        "weather_observations",
        conn,
        if_exists="fail",
        index=False
    )

print(f"{len(df)} records successfully imported.")
