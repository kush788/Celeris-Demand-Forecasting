
import pandas as pd

p = pd.read_csv("reports/quantity_scaling_10x_correction_proposal.csv")
s = pd.read_parquet("data/processed/stockouts_normalized.parquet")

p["Month_Key"] = pd.to_datetime(
    p["Date"], format="mixed", errors="coerce"
).dt.to_period("M").astype(str)

s["Month_Key"] = pd.to_datetime(
    s["Date"], errors="coerce"
).dt.to_period("M").astype(str)

for df in [p, s]:
    df["SKU_Key"] = df["SKU_ID"].astype(str).str.strip().str.upper()
    df["Region_Key"] = df["Region"].astype(str).str.strip().str.upper()

# Match by the actual region and SKU, ignoring month
sku_region = p.merge(
    s[["SKU_Key", "Region_Key", "Month_Key", "Shipped_Units"]],
    on=["SKU_Key", "Region_Key"],
    how="left",
    suffixes=("_proposal", "_stockout")
)

# Match by the actual month and region, ignoring SKU
month_region = p.merge(
    s[["Month_Key", "Region_Key", "SKU_Key"]],
    on=["Month_Key", "Region_Key"],
    how="left",
    suffixes=("_proposal", "_stockout")
)

# Exact key match
exact = p.merge(
    s,
    on=["Month_Key", "SKU_Key", "Region_Key"],
    how="inner"
)

print("========== COVERAGE SUMMARY ==========")
print("Proposal records:", len(p))
print("SKU + region matched:", sku_region["Month_Key_stockout"].notna().sum())
print("Month + region matched:", month_region["SKU_Key_stockout"].notna().sum())
print("Exact month + SKU + region matches:", len(exact))

print("\n========== SKU + REGION COVERAGE ==========")
coverage = (
    sku_region.groupby("Record_ID")
    .agg(
        Stockout_Months=("Month_Key_stockout", "count"),
        Stockout_Regions=("Region_Key", "nunique")
    )
)

print(coverage["Stockout_Months"].describe())

print("\n========== EXACT MATCHES ==========")
print("Exact matches:", len(exact))

print("\n========== FINAL INTERPRETATION ==========")
if len(exact) == 0:
    print("No valid exact-grain shipped-quantity comparisons are available.")
else:
    print("Some valid exact-grain comparisons exist and need aggregation review.")
