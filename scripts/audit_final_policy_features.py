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
    c for c in df.columns
    if c.startswith("event_")
}

customer_channel_features = {
    "Customer_Name",
    "Sales_Channel",
}

excluded = (
    script["macro_features"]
    | script["lifecycle_features"]
    | event_features
    | customer_channel_features
)

excluded = sorted(c for c in excluded if c in df.columns)

df = df.drop(columns=excluded)

X, feature_columns, category_levels = script["prepare_features"](df)

forbidden = {
    "Customer_Name",
    "Sales_Channel",
    "Lifecycle_Status",
    "has_eol_date",
    "months_to_eol",
    "EOL_Date",
    "Launch_Date",
    "SKU_Description",
    "Units_Sold",
}

forbidden |= script["macro_features"]
forbidden |= event_features

print("\n========== FINAL POLICY FEATURE AUDIT ==========")
print("Excluded source columns:", len(excluded))
print("Feature count:", len(feature_columns))
print("Feature matrix shape:", X.shape)

print("\nForbidden columns present:")
print(sorted(set(feature_columns) & forbidden))

print("\nCategorical features:")
print([
    c for c in script["STRICT_CATEGORICAL_COLUMNS"]
    if c in feature_columns
])

print("\nFinal feature list:")
for i, column in enumerate(feature_columns, 1):
    print(f"{i:02d}. {column}")

print("\nMissing numeric values:",
      int(X.select_dtypes(include="number").isna().sum().sum()))

print("\nAudit result:",
      "PASS" if len(feature_columns) == 31
      and not (set(feature_columns) & forbidden)
      else "REVIEW REQUIRED")
