import pandas as pd
from pathlib import Path

files = {
    "Cohort audit": Path("reports/planned_cold_start_cohort_audit.csv"),
    "Existing cold-start forecasts": Path("data/forecasts/planned_cold_start_forecasts.csv"),
}

for name, path in files.items():
    print(f"\n========== {name} ==========")

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        print("Date range:", df["Date"].min(), "to", df["Date"].max())

    print(df.head(8).to_string(index=False))

    if "Selected_Cohort" in df.columns:
        print("\nCohort counts:")
        print(df["Selected_Cohort"].value_counts(dropna=False).to_string())

    if "Status" in df.columns:
        print("\nStatus counts:")
        print(df["Status"].value_counts(dropna=False).to_string())

    if "Prediction_Status" in df.columns:
        print("\nPrediction status:")
        print(df["Prediction_Status"].value_counts(dropna=False).to_string())

print("\n========== PLANNED SKU ATTRIBUTES ==========")

test = pd.read_parquet("data/processed/test_modeling_base.parquet")

planned = test[test["SKU_ID"].isin(["PMP-020", "PTC-029", "THM-012"])]

print(
    planned.groupby("SKU_ID")[
        ["Product_Family", "Size_Class", "Powertrain_Application", "Launch_Date"]
    ].nunique(dropna=False).to_string()
)
