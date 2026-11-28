import runpy
import pandas as pd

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

print("\n========== HISTORY-BASED MISSINGNESS CHECK ==========")

checks = {
    "demand_lag_1": X["demand_history_count"] < 1,
    "demand_lag_2": X["demand_history_count"] < 2,
    "demand_lag_3": X["demand_history_count"] < 3,
    "demand_lag_6": X["demand_history_count"] < 6,
    "demand_lag_12": X["demand_history_count"] < 12,
    "demand_history_mean": X["demand_history_count"] == 0,
}

for feature, expected_missing in checks.items():
    actual_missing = X[feature].isna()

    print(f"\n{feature}")
    print("Actual missing:", int(actual_missing.sum()))
    print("Expected missing:", int(expected_missing.sum()))
    print("Mismatches:", int((actual_missing != expected_missing).sum()))

print("\n========== ROLLING STANDARD DEVIATION CHECK ==========")

for window in [3, 6, 12]:
    feature = f"demand_rolling_std_{window}"
    actual_missing = X[feature].isna()

    expected_missing = X["demand_history_count"] < 2

    print(f"\n{feature}")
    print("Actual missing:", int(actual_missing.sum()))
    print("Expected missing with fewer than 2 history points:",
          int(expected_missing.sum()))
    print("Mismatches:", int((actual_missing != expected_missing).sum()))
