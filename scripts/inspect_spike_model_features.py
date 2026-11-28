import pandas as pd
import numpy as np

path = "data/processed/test_demand_features_final_bss036.parquet"
df = pd.read_parquet(path)
df["Date"] = pd.to_datetime(df["Date"])

pairs = [
    ("PTC-078", "Latin America", ["2026-11-01", "2027-01-01", "2027-02-01", "2027-05-01", "2028-05-01"]),
    ("BSS-080", "North America", ["2027-07-01", "2027-08-01", "2027-09-01", "2027-10-01", "2027-11-01", "2027-12-01"]),
    ("PTC-078", "Asia Pacific", ["2027-07-01", "2027-08-01", "2028-01-01", "2028-02-01", "2028-05-01"]),
    ("BSS-080", "Latin America", ["2026-11-01", "2027-08-01", "2027-09-01", "2028-03-01", "2028-04-01"]),
    ("BSS-008", "North America", ["2026-11-01", "2027-01-01", "2027-03-01", "2027-05-01", "2027-07-01"]),
]

dynamic_terms = (
    "demand_lag_",
    "demand_rolling_",
    "demand_history_",
    "demand_expanding_",
    "month_sin",
    "month_cos",
    "year_index",
)

for sku, region, dates in pairs:
    print("\n" + "=" * 90)
    print(f"{sku} | {region}")
    print("=" * 90)

    subset = df[
        (df["SKU_ID"] == sku) &
        (df["Region"] == region) &
        (df["Date"].isin(pd.to_datetime(dates)))
    ].copy().sort_values("Date")

    if subset.empty:
        print("No matching rows.")
        continue

    dynamic_cols = [
        c for c in subset.columns
        if c.startswith(dynamic_terms)
    ]

    other_cols = [
        c for c in subset.columns
        if c not in [
            "Date", "SKU_ID", "Region", "Units_Sold",
            "Launch_Date", "EOL_Date", "SKU_Description"
        ] + dynamic_cols
    ]

    print("\nDEMAND / CALENDAR FEATURES:")
    print(
        subset[["Date"] + dynamic_cols]
        .to_string(index=False)
    )

    print("\nOTHER MODEL INPUT FEATURES:")
    available = [
        c for c in other_cols
        if subset[c].notna().any()
    ]

    print(
        subset[["Date"] + available]
        .to_string(index=False)
    )

print("\nSUCCESS: Future model-input feature inspection completed.")
