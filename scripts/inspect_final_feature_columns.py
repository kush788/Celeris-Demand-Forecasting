import pandas as pd

df = pd.read_parquet("data/processed/train_demand_features.parquet")

print("Total columns:", len(df.columns))
print("\nCustomer/channel columns:")
print([c for c in df.columns if c in ["Customer_Name", "Sales_Channel"]])

print("\nLifecycle columns:")
print([c for c in df.columns if "lifecycle" in c.lower()
       or c in ["Lifecycle_Status", "has_eol_date", "months_to_eol",
                "months_since_launch"]])

print("\nAll feature columns:")
for c in df.columns:
    print(c)
