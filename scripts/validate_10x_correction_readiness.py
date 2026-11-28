
import pandas as pd
import numpy as np

proposal = pd.read_csv(
    "reports/quantity_scaling_10x_correction_proposal.csv"
)

train = pd.read_parquet(
    "data/processed/train_cleaned.parquet"
)

print("========== RECORD ID VALIDATION ==========")

print("Proposal rows:", len(proposal))
print("Unique proposal IDs:", proposal["Record_ID"].nunique())
print("Training rows:", len(train))

if proposal["Record_ID"].duplicated().any():
    raise ValueError("Duplicate proposal Record IDs")

if train["Record_ID"].duplicated().any():
    raise ValueError("Duplicate training Record IDs")

# Rename training quantity to avoid column collision
train_subset = train[["Record_ID", "Units_Sold"]].rename(
    columns={"Units_Sold": "Cleaned_Units_Sold"}
)

matched = proposal.merge(
    train_subset,
    on="Record_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

matched_count = (matched["_merge"] == "both").sum()

print("Matched training records:", matched_count)
print("Unmatched records:", (matched["_merge"] == "left_only").sum())

if matched_count != len(proposal):
    raise ValueError("Some proposal records did not match training data")

print("\n========== ORIGINAL QUANTITY CHECK ==========")

matched["Original_Matches"] = np.isclose(
    matched["Original_Units_Sold"],
    matched["Cleaned_Units_Sold"],
    equal_nan=False
)

print("Original quantities match:", matched["Original_Matches"].sum())
print("Original quantities mismatch:", (~matched["Original_Matches"]).sum())

print("\n========== PROPOSED QUANTITY CHECK ==========")

proposed = pd.to_numeric(
    matched["Proposed_Units_Sold"],
    errors="coerce"
)

valid = proposed.notna() & np.isfinite(proposed)

integer = valid & np.isclose(proposed, np.round(proposed))
nonnegative = valid & (proposed >= 0)
lower = valid & (proposed < matched["Cleaned_Units_Sold"])

print("Valid numeric quantities:", valid.sum())
print("Integer quantities:", integer.sum())
print("Nonnegative quantities:", nonnegative.sum())
print("Lower than original:", lower.sum())

print("\n========== FINAL READINESS ==========")

checks = {
    "All proposal IDs matched": matched["_merge"].eq("both").all(),
    "Original quantities match": matched["Original_Matches"].all(),
    "All proposed quantities are integers": integer.all(),
    "All proposed quantities are nonnegative": nonnegative.all(),
    "All proposed quantities are lower": lower.all(),
}

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\nREADY:", all(checks.values()))
