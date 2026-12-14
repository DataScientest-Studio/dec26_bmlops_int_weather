import pandas as pd
import sqlite3



df = pd.read_csv("src/data/raw/weatherAUS.csv")
print(df.head())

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
