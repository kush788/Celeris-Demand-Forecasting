
import pandas as pd

proposal = pd.read_csv(
    "reports/quantity_scaling_10x_correction_proposal.csv"
)

stockouts = pd.read_parquet(
    "data/processed/stockouts_normalized.parquet"
)

train = pd.read_parquet(
    "data/processed/train_cleaned.parquet"
)

# Parse proposal dates with mixed formats
proposal["Parsed_Date"] = pd.to_datetime(
    proposal["Date"],
    format="mixed",
    errors="coerce"
)

proposal["Month_Key"] = proposal["Parsed_Date"].dt.to_period("M").astype(str)

# Normalize keys
for df in [proposal, stockouts, train]:
    df["SKU_Key"] = df["SKU_ID"].astype(str).str.strip().str.upper()
    df["Region_Key"] = df["Region"].astype(str).str.strip().str.upper()

stockouts["Month_Key"] = (
    pd.to_datetime(stockouts["Date"]).dt.to_period("M").astype(str)
)

train["Month_Key"] = (
    pd.to_datetime(train["Date"]).dt.to_period("M").astype(str)
)

# Find records with matching month and SKU but different regions
partial = proposal.merge(
    stockouts,
    on=["Month_Key", "SKU_Key"],
    how="inner",
    suffixes=("_proposal", "_stockout")
)

partial = partial[
    partial["Region_Key_proposal"] != partial["Region_Key_stockout"]
]

print("========== REGION DISCREPANCIES ==========")
print("Records:", len(partial))

for _, row in partial.iterrows():
    month = row["Month_Key"]
    sku = row["SKU_Key"]
    record_id = row["Record_ID"]

    print("\n" + "=" * 75)
    print(f"Record: {record_id} | Month: {month} | SKU: {sku}")
    print(f"Proposal region: {row['Region_proposal']}")
    print(f"Stockout region: {row['Region_stockout']}")

    print("\n--- Proposal record ---")
    print(
        proposal.loc[
            proposal["Record_ID"] == record_id,
            ["Record_ID", "Date", "SKU_ID", "Region",
             "Units_Sold", "Proposed_Units_Sold"]
        ].to_string(index=False)
    )

    print("\n--- All stockout records for this month + SKU ---")
    stockout_matches = stockouts[
        (stockouts["Month_Key"] == month) &
        (stockouts["SKU_Key"] == sku)
    ]

    print(
        stockout_matches[
            ["Date", "SKU_ID", "Region", "Shipped_Units",
             "Requested_Units", "Backordered_Units"]
        ].to_string(index=False)
    )

    print("\n--- All cleaned sales records for this month + SKU ---")
    train_matches = train[
        (train["Month_Key"] == month) &
        (train["SKU_Key"] == sku)
    ]

    columns = [
        "Record_ID", "Date", "SKU_ID", "Region",
        "Units_Sold", "Unit_Price_USD", "Revenue_USD"
    ]

    print(
        train_matches[columns].to_string(index=False)
        if len(train_matches)
        else "No matching cleaned sales records"
    )

print("\n========== SUMMARY ==========")
print("Partial matches inspected:", len(partial))
print("Proposal rows with invalid dates:", proposal["Month_Key"].eq("NaT").sum())
