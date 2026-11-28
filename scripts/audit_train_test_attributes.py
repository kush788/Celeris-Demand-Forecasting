import pandas as pd
from pathlib import Path

DATA = Path("data/processed")

train = pd.read_parquet(DATA / "train_modeling_base.parquet")
test = pd.read_parquet(DATA / "test_modeling_base.parquet")

ATTRIBUTES = [
    "Product_Family",
    "Customer_Name",
    "Sales_Channel",
]

def audit_dataset(name, df):
    print(f"\n{'=' * 75}")
    print(f"{name.upper()} ATTRIBUTE AUDIT")
    print(f"{'=' * 75}")

    for col in ATTRIBUTES:
        print(f"\n--- {col} ---")

        if col not in df.columns:
            print("COLUMN NOT PRESENT")
            continue

        values = df[col].astype("string").str.strip()
        values = values.replace("", pd.NA)

        print("Rows:", len(df))
        print("Missing:", int(values.isna().sum()))
        print("Missing %:", round(values.isna().mean() * 100, 2))
        print("Distinct non-null values:", values.nunique())

        if "SKU_ID" in df.columns:
            temp = pd.DataFrame({
                "SKU_ID": df["SKU_ID"],
                "value": values,
            })

            per_sku = (
                temp.dropna(subset=["value"])
                .groupby("SKU_ID")["value"]
                .nunique()
            )

            conflicts = per_sku[per_sku > 1]

            print("SKUs with multiple non-null values:", len(conflicts))

            if col == "Product_Family" and len(conflicts):
                print("Product family conflicts:")
                print(conflicts.to_string())

        if {"SKU_ID", "Region", "Date"}.issubset(df.columns):
            temp = pd.DataFrame({
                "SKU_ID": df["SKU_ID"],
                "Region": df["Region"],
                "Date": pd.to_datetime(df["Date"]),
                "value": values,
            })

            per_pair = (
                temp.dropna(subset=["value"])
                .groupby(["SKU_ID", "Region"])["value"]
                .nunique()
            )

            print(
                "SKU-region pairs with multiple non-null values:",
                int((per_pair > 1).sum())
            )

            if name == "test":
                monthly = (
                    temp.groupby("Date")["value"]
                    .agg(
                        rows="size",
                        non_null="count",
                        distinct="nunique",
                    )
                )
                print("\nMonthly availability:")
                print(monthly.to_string())

audit_dataset("train", train)
audit_dataset("test", test)

print("\n========== TRAIN / TEST COLUMN PRESENCE ==========")
for col in ATTRIBUTES:
    print(
        f"{col:20} | train: {col in train.columns} "
        f"| test: {col in test.columns}"
    )

print("\n========== AUDIT COMPLETE ==========")
