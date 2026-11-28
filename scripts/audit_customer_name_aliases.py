import re
import pandas as pd
from pathlib import Path

DATA = Path("data/processed")

train = pd.read_parquet(DATA / "train_modeling_base.parquet")
test = pd.read_parquet(DATA / "test_modeling_base.parquet")

df = pd.concat(
    [train[["Customer_Name"]], test[["Customer_Name"]]],
    ignore_index=True
)

def normalize_name(value):
    if pd.isna(value):
        return "<MISSING>"

    value = str(value).strip().casefold()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[.,]", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s+(inc|incorporated)$", "", value)

    return value

df["Normalized_Name"] = df["Customer_Name"].apply(normalize_name)

print("\n========== CUSTOMER NAME ALIAS AUDIT ==========")

for normalized, group in df.groupby("Normalized_Name"):
    variants = sorted(group["Customer_Name"].dropna().unique())

    if len(variants) > 1:
        print(f"\nNormalized: {normalized}")
        print("Variants:")
        for value in variants:
            count = (group["Customer_Name"] == value).sum()
            print(f"  {value!r}: {count}")

print("\n========== CUSTOMER NAME SUMMARY ==========")
print("Total rows:", len(df))
print("Distinct raw names:", df["Customer_Name"].nunique())
print("Distinct normalized names:", df["Normalized_Name"].nunique())
print("Missing names:", df["Customer_Name"].isna().sum())
