from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

DATA_PATH = Path("data/raw/weatherAUS.csv")
OUTPUT_HTML = Path("reports/drift_report.html")
CUTOFF_DATE = "2015-01-01"

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], format="mixed")
df = df.sort_values("Date")

print("Date range:", df["Date"].min(), "to", df["Date"].max())

reference_data = df[df["Date"] < pd.Timestamp(CUTOFF_DATE)]
current_data = df[df["Date"] >= pd.Timestamp(CUTOFF_DATE)]

print(f"Reference rows: {len(reference_data)} | Current rows: {len(current_data)}")

feature_cols = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Temp9am",
    "Temp3pm",
    "WindGustSpeed",
    "Location",
]
cols_to_check = [c for c in feature_cols if c in df.columns]

report = Report([DataDriftPreset()])
eval_result = report.run(
    reference_data=reference_data[cols_to_check],
    current_data=current_data[cols_to_check],
)

OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
eval_result.save_html(str(OUTPUT_HTML))
print(f"Saved drift report to {OUTPUT_HTML.resolve()}")
