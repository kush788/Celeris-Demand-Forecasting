
import pandas as pd
from pathlib import Path

reports = Path("reports")

proposal = pd.read_csv(
    reports / "quantity_scaling_10x_correction_proposal.csv"
)

evidence = pd.read_csv(
    reports / "quantity_correction_candidates_10x_evidence_tiers.csv"
)

print("Evidence file columns:")
print(evidence.columns.tolist())

if "Record_ID" not in evidence.columns:
    raise ValueError("Missing Record_ID in evidence file")

if "Evidence_Tier" not in evidence.columns:
    raise ValueError("Missing Evidence_Tier in evidence file")

if proposal["Record_ID"].duplicated().any():
    raise ValueError("Duplicate proposal Record_IDs")

if evidence["Record_ID"].duplicated().any():
    raise ValueError("Duplicate evidence Record_IDs")

check = proposal[
    ["Record_ID", "Evidence_Tier"]
].merge(
    evidence[["Record_ID", "Evidence_Tier"]],
    on="Record_ID",
    how="left",
    suffixes=("_proposal", "_audit"),
    validate="one_to_one"
)

print("\n========== EVIDENCE CONSISTENCY ==========")
print("Proposal records:", len(proposal))
print("Matched evidence records:", check["Evidence_Tier_audit"].notna().sum())

check["Tier_Match"] = (
    check["Evidence_Tier_proposal"] ==
    check["Evidence_Tier_audit"]
)

print("Matching classifications:", check["Tier_Match"].sum())
print("Mismatching classifications:", (~check["Tier_Match"]).sum())

print("\nProposal classifications:")
print(check["Evidence_Tier_proposal"].value_counts(dropna=False))

print("\nIndependent audit classifications:")
print(check["Evidence_Tier_audit"].value_counts(dropna=False))

print("\nMismatches:")
print(
    check.loc[
        ~check["Tier_Match"],
        ["Record_ID", "Evidence_Tier_proposal", "Evidence_Tier_audit"]
    ].to_string(index=False)
)
