
import pandas as pd
import numpy as np

from demand_forecasting.utils.paths import (
    REPORTS,
    DATA_PROCESSED,
)

PROPOSAL = REPORTS / "quantity_scaling_10x_correction_proposal.csv"
STOCKOUTS = DATA_PROCESSED / "stockouts_normalized.parquet"

proposal = pd.read_csv(PROPOSAL)
stock = pd.read_parquet(STOCKOUTS)

proposal["Date"] = pd.to_datetime(proposal["Date"], errors="coerce")
stock["Date"] = pd.to_datetime(stock["Date"], errors="coerce")

# Standardize join keys.
for df in [proposal, stock]:
    df["SKU_ID"] = df["SKU_ID"].astype(str).str.strip().str.upper()
    df["Region"] = (
        df["Region"].astype(str).str.strip().str.upper()
        .replace({
            "APAC": "ASIA PACIFIC",
            "INDIA": "INDIA",
            "NORTH AMERICA": "NORTH AMERICA",
        })
    )
    df["Month_Key"] = df["Date"].dt.to_period("M")

# Check stockout grain before joining.
stock_keys = ["Month_Key", "SKU_ID", "Region"]

print("========== STOCKOUT GRAIN CHECK ==========")
print("Stockout rows:", len(stock))
print("Duplicate monthly SKU-region keys:",
      stock.duplicated(stock_keys).sum())

if stock.duplicated(stock_keys).any():
    raise ValueError(
        "Stockout file has duplicate monthly SKU-region keys. "
        "Resolve aggregation before comparison."
    )

# Match on month, SKU and region.
merged = proposal.merge(
    stock[
        stock_keys + [
            "Shipped_Units",
            "Requested_Units",
            "Backordered_Units",
            "Lost_Units",
        ]
    ],
    on=stock_keys,
    how="left",
    validate="many_to_one",
    indicator=True,
)

matched = merged[merged["_merge"] == "both"].copy()

print("\n========== MATCH COVERAGE ==========")
print("Proposal rows:", len(proposal))
print("Matched rows:", len(matched))
print("Unmatched rows:", len(merged) - len(matched))
print("Match rate:", round(len(matched) / len(proposal) * 100, 2), "%")

# Numeric comparisons.
for col in [
    "Units_Sold",
    "Proposed_Units_Sold",
    "Shipped_Units",
    "Requested_Units",
    "Backordered_Units",
    "Lost_Units",
]:
    merged[col] = pd.to_numeric(merged[col], errors="coerce")

matched = merged[merged["_merge"] == "both"].copy()

matched["Original_vs_Shipped_Diff"] = (
    matched["Units_Sold"] - matched["Shipped_Units"]
)

matched["Proposed_vs_Shipped_Diff"] = (
    matched["Proposed_Units_Sold"] - matched["Shipped_Units"]
)

matched["Original_Absolute_Error"] = (
    matched["Original_vs_Shipped_Diff"].abs()
)

matched["Proposed_Absolute_Error"] = (
    matched["Proposed_vs_Shipped_Diff"].abs()
)

print("\n========== QUANTITY COMPARISON ==========")
print("Matched records:", len(matched))
print("Original exact matches:",
      (matched["Original_Absolute_Error"] == 0).sum())
print("Proposed exact matches:",
      (matched["Proposed_Absolute_Error"] == 0).sum())

print("\nMedian absolute error:")
print("Original:",
      matched["Original_Absolute_Error"].median())
print("Proposed:",
      matched["Proposed_Absolute_Error"].median())

print("\nMean absolute error:")
print("Original:",
      matched["Original_Absolute_Error"].mean())
print("Proposed:",
      matched["Proposed_Absolute_Error"].mean())

print("\n========== SAMPLE ==========")
print(
    matched[
        [
            "Record_ID",
            "SKU_ID",
            "Date",
            "Region",
            "Units_Sold",
            "Proposed_Units_Sold",
            "Shipped_Units",
            "Requested_Units",
            "Backordered_Units",
        ]
    ].head(20).to_string(index=False)
)

output = REPORTS / "quantity_scaling_10x_shipped_validation.csv"
merged.to_csv(output, index=False)

print("\nSaved:", output)
