
import pandas as pd

p = pd.read_csv("reports/quantity_scaling_10x_correction_proposal.csv")
s = pd.read_parquet("data/processed/stockouts_normalized.parquet")

p["Month_Key"] = pd.to_datetime(
    p["Date"], format="%Y-%m", errors="coerce"
).dt.to_period("M").astype(str)

s["Month_Key"] = pd.to_datetime(
    s["Date"], errors="coerce"
).dt.to_period("M").astype(str)

p["SKU_Key"] = p["SKU_ID"].astype(str).str.strip().str.upper()
s["SKU_Key"] = s["SKU_ID"].astype(str).str.strip().str.upper()

p["Region_Key"] = p["Region"].astype(str).str.strip().str.upper()
s["Region_Key"] = s["Region"].astype(str).str.strip().str.upper()

print("========== INVALID PROPOSAL DATES ==========")
print(p[p["Month_Key"] == "NaT"][["Record_ID", "Date", "SKU_ID", "Region"]])

print("\n========== MONTH + SKU PARTIAL MATCHES ==========")

partial = p.merge(
    s,
    on=["Month_Key", "SKU_Key"],
    how="inner",
    suffixes=("_proposal", "_stockout")
)

print("Partial matches:", len(partial))

if len(partial):
    print(
        partial[
            [
                "Record_ID",
                "Month_Key",
                "SKU_Key",
                "Region_proposal",
                "Region_stockout",
                "Units_Sold",
                "Proposed_Units_Sold",
                "Shipped_Units",
            ]
        ].to_string(index=False)
    )
else:
    print("No partial matches found.")
