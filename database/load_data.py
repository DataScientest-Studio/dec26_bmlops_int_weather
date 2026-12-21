import os
import pandas as pd
from sqlalchemy import create_engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://mlops:mlops@localhost:5432/weather_db")
# For quick local Phase 1 testing without Postgres running yet, swap to:
# DB_URL = "sqlite:///data/weather.db"

def ingest_raw_data(csv_path: str = "data/raw/weatherAUS.csv"):
    df = pd.read_csv(csv_path)
    df.columns = [c.lower() for c in df.columns]  # Normalize column names for SQL
    df["date"] = pd.to_datetime(df["date"])
    
    engine = create_engine(DB_URL)
    df.to_sql("weather_data", engine, if_exists="replace", index=False, chunksize=5000)
    print(f"Successfully loaded {len(df)} rows into 'weather_data'.")

if __name__ == "__main__":
    ingest_raw_data()