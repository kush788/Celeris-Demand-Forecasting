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

print("\n========== ROLLING FEATURE MISSINGNESS AUDIT ==========")

for window in [3, 6, 12]:

    count_col = f"demand_rolling_count_{window}"
    mean_col = f"demand_rolling_mean_{window}"
    std_col = f"demand_rolling_std_{window}"

    count = X[count_col]

    checks = {
        mean_col: count == 0,
        std_col: count < 2,
    }

    for feature, expected_missing in checks.items():
        actual_missing = X[feature].isna()

        print(f"\n{feature}")
        print("Actual missing:", int(actual_missing.sum()))
        print("Expected missing from rolling count:",
              int(expected_missing.sum()))
        print("Mismatches:",
              int((actual_missing != expected_missing).sum()))

print("\n========== ROLLING COUNT DISTRIBUTIONS ==========")

for window in [3, 6, 12]:
    col = f"demand_rolling_count_{window}"
    print(f"\n{col}")
    print(X[col].value_counts(dropna=False).sort_index().to_string())
