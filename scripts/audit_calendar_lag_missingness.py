import pandas as pd
import runpy

script = runpy.run_path(
    "scripts/rolling_origin_final_policy_backtest.py"
)

df = pd.read_parquet(
    "data/processed/train_demand_features.parquet"
)

df["Date"] = pd.to_datetime(df["Date"])

event_features = {
    c for c in df.columns if c.startswith("event_")
}

excluded = (
    script["macro_features"]
    | script["lifecycle_features"]
    | event_features
    | {"Customer_Name", "Sales_Channel"}
)

df = df.drop(
    columns=[c for c in excluded if c in df.columns]
)

X, feature_columns, category_levels = script["prepare_features"](df)

keys = ["SKU_ID", "Region", "Date"]

lookup = pd.MultiIndex.from_frame(df[keys])

print("\n========== CALENDAR-MONTH LAG AUDIT ==========")

for lag in [1, 2, 3, 6, 12]:

    feature = f"demand_lag_{lag}"

    prior_dates = df["Date"] - pd.DateOffset(months=lag)

    expected_exists = pd.MultiIndex.from_arrays([
        df["SKU_ID"],
        df["Region"],
        prior_dates
    ]).isin(lookup)

    expected_missing = ~expected_exists
    actual_missing = X[feature].isna()

    print(f"\n{feature}")
    print("Actual missing:", int(actual_missing.sum()))
    print("Expected missing (prior calendar month absent):",
          int(expected_missing.sum()))
    print("Missingness mismatches:",
          int((actual_missing != expected_missing).sum()))

    print("Missing although prior month exists:",
          int((actual_missing & expected_exists).sum()))

    print("Present although prior month absent:",
          int((~actual_missing & expected_missing).sum()))

print("\n========== END OF AUDIT ==========")
