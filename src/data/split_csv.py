"""Split an csv file into # parts same size."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_CSV = PROJECT_ROOT / "src/data/raw"

def split_csv(parts_cnt):
    df = pd.read_csv(PATH_DIR_CSV / "weatherAUS.csv")

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort data chronologically
    df = df.sort_values("Date", ascending=True)

    # Split DataFrame into five approximately equal parts
    indices = np.array_split(np.arange(len(df)), parts_cnt)

    # Save each part as a separate CSV file
    for i, idx in enumerate(indices, start=1):
        df.iloc[idx].to_csv(PATH_DIR_CSV / f"weatherAUS_part_{i}.csv", index=False)


if __name__ == "__main__":
    parts_cnt = 5
    split_csv(parts_cnt)
