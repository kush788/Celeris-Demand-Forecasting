import re
import pandas as pd
from pathlib import Path

DATA = Path("data/processed")

train = pd.read_parquet(DATA / "train_modeling_base.parquet")
test = pd.read_parquet(DATA / "test_modeling_base.parquet")

df = pd.concat(
    [train[["Sales_Channel"]], test[["Sales_Channel"]]],
    ignore_index=True
)

def normalize_channel(value):
    if pd.isna(value):
        return "<MISSING>"

    value = str(value).strip().casefold()
    value = re.sub(r"[\s_-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    aliases = {
        "t1 distributor": "tier 1 distributor",
        "tier 1 distributor": "tier 1 distributor",
        "oem direct": "direct oem",
        "direct oem": "direct oem",
        "after market": "aftermarket",
    }

    return aliases.get(value, value)

df["Normalized_Channel"] = df["Sales_Channel"].apply(normalize_channel)

print("\n========== SALES CHANNEL ALIAS AUDIT ==========")

for normalized, group in df.groupby("Normalized_Channel"):
    variants = sorted(group["Sales_Channel"].dropna().unique())

    if len(variants) > 1:
        print(f"\nNormalized: {normalized}")
        for value in variants:
            count = (group["Sales_Channel"] == value).sum()
            print(f"  {value!r}: {count}")

print("\n========== SALES CHANNEL SUMMARY ==========")
print("Total rows:", len(df))
print("Distinct raw channels:", df["Sales_Channel"].nunique())
print("Distinct normalized channels:", df["Normalized_Channel"].nunique())
print("Missing channels:", df["Sales_Channel"].isna().sum())
