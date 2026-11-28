import runpy
import pandas as pd
import numpy as np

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

numeric = X.select_dtypes(include="number")

missing = pd.DataFrame({
    "Missing_Count": numeric.isna().sum(),
    "Missing_Pct": numeric.isna().mean().mul(100).round(2),
})

missing = missing[missing["Missing_Count"] > 0]
missing = missing.sort_values("Missing_Count", ascending=False)

print("\n========== MISSING VALUE AUDIT ==========")
print(missing.to_string())

print("\nTotal missing numeric values:",
      int(numeric.isna().sum().sum()))

print("\nInfinite numeric values:",
      int(np.isinf(numeric.to_numpy()).sum()))

print("\nRows with at least one missing numeric feature:",
      int(numeric.isna().any(axis=1).sum()))

print("\nRows with all numeric features present:",
      int(numeric.notna().all(axis=1).sum()))
