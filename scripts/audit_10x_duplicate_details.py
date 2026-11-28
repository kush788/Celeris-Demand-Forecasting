
import pandas as pd
from demand_forecasting.utils.paths import REPORTS, DATA_RAW

RAW = DATA_RAW / "train.csv"
INPUT = REPORTS / "quantity_scaling_10x_source_pattern_records.csv"

raw = pd.read_csv(RAW)
matches = pd.read_csv(INPUT)

duplicate_ids = (
    matches["Record_ID"]
    .value_counts()
    .loc[lambda x: x > 1]
    .index
    .tolist()
)

print("========== DUPLICATE RECORD DETAIL ==========")

for record_id in duplicate_ids:
    rows = raw[raw["Record_ID"] == record_id].copy()

    print(f"\nRecord ID: {record_id}")
    print("Number of raw rows:", len(rows))

    # Compare all columns, including metadata and timestamps.
    differences = [
        col for col in rows.columns
        if rows[col].nunique(dropna=False) > 1
    ]

    if differences:
        print("Conflicting columns:", differences)
        print(rows.to_string(index=False))
    else:
        print("Classification: EXACT DUPLICATE")
        print(rows.iloc[0].to_string())

print("\n========== SUMMARY ==========")
print("Duplicate IDs inspected:", len(duplicate_ids))

print("\n========== CANDIDATE COUNT ==========")
print("Unique candidate IDs:", matches["Record_ID"].nunique())
print("Raw candidate rows:", len(matches))

