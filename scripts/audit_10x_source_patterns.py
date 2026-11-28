
import pandas as pd
from demand_forecasting.utils.paths import REPORTS, DATA_RAW

EVIDENCE = REPORTS / "quantity_correction_candidates_10x_evidence_tiers.csv"
RAW = DATA_RAW / "train.csv"

evidence = pd.read_csv(EVIDENCE)
raw = pd.read_csv(RAW)

strong_ids = set(
    evidence.loc[
        evidence["Evidence_Tier"] == "STRONG_QUANTITY_SCALING_EVIDENCE",
        "Record_ID"
    ].astype(str)
)

raw["Record_ID"] = raw["Record_ID"].astype(str)
matches = raw[raw["Record_ID"].isin(strong_ids)].copy()

print("========== SOURCE PATTERN AUDIT ==========")
print("Expected unique IDs:", len(strong_ids))
print("Raw matching rows:", len(matches))
print("Unique matching IDs:", matches["Record_ID"].nunique())

print("\n========== DUPLICATE ID CHECK ==========")
duplicate_counts = matches.groupby("Record_ID").size()
duplicates = duplicate_counts[duplicate_counts > 1]

print("IDs with multiple raw rows:", len(duplicates))
print(duplicates.to_string() if len(duplicates) else "None")

# Use one row per ID for distribution summaries.
unique = matches.drop_duplicates("Record_ID", keep="first").copy()

for col in [
    "Customer_Name",
    "Sales_Channel",
    "Product_Family",
    "Business_Unit",
    "Region",
    "SKU_ID",
]:
    print(f"\n========== {col} ==========")
    if col not in unique.columns:
        print("Column not found")
        continue

    print("Distinct values:", unique[col].nunique(dropna=True))
    print(unique[col].value_counts(dropna=False).head(25).to_string())

print("\n========== LOAD TIMESTAMP ==========")
if "Load_Timestamp" in unique.columns:
    print(
        pd.to_datetime(
            unique["Load_Timestamp"], errors="coerce"
        ).describe().to_string()
    )

output = REPORTS / "quantity_scaling_10x_source_pattern_records.csv"
matches.to_csv(output, index=False)

print("\nSaved:", output)
