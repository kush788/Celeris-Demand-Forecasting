
import pandas as pd
from pathlib import Path

reports = Path("reports")

proposal = pd.read_csv(
    reports / "quantity_scaling_10x_correction_proposal.csv"
)

evidence = pd.read_csv(
    reports / "quantity_correction_candidates_10x_evidence_tiers.csv"
)

# Merge evidence without duplicating proposal records
if "Record_ID" not in evidence.columns:
    raise ValueError("Evidence file has no Record_ID column")

evidence = evidence.drop_duplicates("Record_ID")

summary = proposal.merge(
    evidence,
    on="Record_ID",
    how="left",
    suffixes=("", "_evidence"),
    validate="one_to_one"
)

# Preserve original and proposed quantities
summary["Correction_Status_Final"] = "PROPOSED_NOT_APPLIED"

summary["Shipped_Validation_Status"] = (
    "NOT_VALIDATED_NO_EXACT_MONTH_SKU_REGION_MATCH"
)

summary["Correction_Impact"] = (
    summary["Original_Units_Sold"] -
    summary["Proposed_Units_Sold"]
)

output = reports / "quantity_scaling_10x_final_evidence_summary.csv"
summary.to_csv(output, index=False)

print("========== FINAL EVIDENCE SUMMARY ==========")
print("Rows:", len(summary))
print("Unique Record IDs:", summary["Record_ID"].nunique())

print("\nEvidence tiers:")
print(summary["Evidence_Tier"].value_counts(dropna=False))

print("\nCorrection status:")
print(summary["Correction_Status_Final"].value_counts())

print("\nShipped validation:")
print(summary["Shipped_Validation_Status"].value_counts())

print("\nOriginal quantity total:", summary["Original_Units_Sold"].sum())
print("Proposed quantity total:", summary["Proposed_Units_Sold"].sum())
print("Total proposed reduction:", summary["Correction_Impact"].sum())

print("\nSaved:", output)
