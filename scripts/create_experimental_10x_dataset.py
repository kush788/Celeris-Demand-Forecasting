
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data/processed/train_cleaned.parquet"

PROPOSAL_PATH = (
    PROJECT_ROOT / "reports/quantity_scaling_10x_correction_proposal.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/train_cleaned_experimental_10x_corrected.parquet"
)

AUDIT_PATH = (
    PROJECT_ROOT
    / "reports/experimental_10x_correction_audit.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading original training data and correction proposal...")

train = pd.read_parquet(TRAIN_PATH)
proposal = pd.read_csv(PROPOSAL_PATH)

print("Original training rows:", len(train))
print("Proposal rows:", len(proposal))


# ============================================================
# SAFETY CHECKS
# ============================================================

required_train = {"Record_ID", "Units_Sold"}
required_proposal = {
    "Record_ID",
    "Original_Units_Sold",
    "Proposed_Units_Sold",
}

if not required_train.issubset(train.columns):
    raise ValueError("Required columns missing from training data.")

if not required_proposal.issubset(proposal.columns):
    raise ValueError("Required columns missing from proposal.")

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Experimental dataset already exists: {OUTPUT_PATH}\n"
        "Move or rename it before creating another version."
    )

if AUDIT_PATH.exists():
    raise FileExistsError(
        f"Audit file already exists: {AUDIT_PATH}\n"
        "Move or rename it before creating another version."
    )

if train["Record_ID"].duplicated().any():
    raise ValueError("Duplicate Record_ID values in training data.")

if proposal["Record_ID"].duplicated().any():
    raise ValueError("Duplicate Record_ID values in proposal.")

if proposal["Record_ID"].isna().any():
    raise ValueError("Missing Record_ID in proposal.")


# ============================================================
# VALIDATE PROPOSAL QUANTITIES
# ============================================================

proposal["Original_Units_Sold"] = pd.to_numeric(
    proposal["Original_Units_Sold"], errors="coerce"
)

proposal["Proposed_Units_Sold"] = pd.to_numeric(
    proposal["Proposed_Units_Sold"], errors="coerce"
)

if proposal[
    ["Original_Units_Sold", "Proposed_Units_Sold"]
].isna().any().any():
    raise ValueError("Missing or invalid quantities in proposal.")

original_values = proposal["Original_Units_Sold"].to_numpy()
proposed_values = proposal["Proposed_Units_Sold"].to_numpy()

if not np.isfinite(original_values).all():
    raise ValueError("Non-finite original quantities.")

if not np.isfinite(proposed_values).all():
    raise ValueError("Non-finite proposed quantities.")

if not np.isclose(
    proposed_values, np.round(proposed_values)
).all():
    raise ValueError("Proposed quantities must be integers.")

if (proposed_values < 0).any():
    raise ValueError("Negative proposed quantities found.")

if not (proposed_values < original_values).all():
    raise ValueError("Every proposed quantity must be lower than original.")


# ============================================================
# MATCH PROPOSALS TO ORIGINAL TRAINING DATA
# ============================================================

matched = proposal.merge(
    train[["Record_ID", "Units_Sold"]].rename(
        columns={"Units_Sold": "Current_Training_Units"}
    ),
    on="Record_ID",
    how="left",
    validate="one_to_one",
    indicator=True,
)

if not matched["_merge"].eq("both").all():
    raise ValueError("Some proposal records do not match training data.")

if not np.isclose(
    matched["Original_Units_Sold"],
    matched["Current_Training_Units"],
).all():
    raise ValueError("Original quantity mismatch detected.")

print("\nAll proposal records matched successfully.")


# ============================================================
# CREATE EXPERIMENTAL COPY
# ============================================================

experimental = train.copy(deep=True)

proposal_lookup = proposal.set_index("Record_ID")[
    "Proposed_Units_Sold"
]

# Replace only the proposed Record_ID quantities.
experimental["Units_Sold"] = experimental["Units_Sold"].astype(float)

experimental["Units_Sold"] = experimental["Record_ID"].map(
    proposal_lookup
).where(
    experimental["Record_ID"].isin(proposal_lookup.index),
    experimental["Units_Sold"],
)


# ============================================================
# CREATE AUDIT REPORT
# ============================================================

audit = matched[
    [
        "Record_ID",
        "Original_Units_Sold",
        "Proposed_Units_Sold",
    ]
].copy()

audit["Quantity_Change"] = (
    audit["Proposed_Units_Sold"]
    - audit["Original_Units_Sold"]
)

audit["Correction_Multiplier"] = (
    audit["Proposed_Units_Sold"]
    / audit["Original_Units_Sold"]
)

audit["Correction_Status"] = "EXPERIMENTAL_NOT_GROUND_TRUTH"


# ============================================================
# VERIFY EXPERIMENTAL DATASET
# ============================================================

changed_mask = ~np.isclose(
    train["Units_Sold"].to_numpy(dtype=float),
    experimental["Units_Sold"].to_numpy(dtype=float),
    equal_nan=True,
)

changed_count = int(changed_mask.sum())

if changed_count != len(proposal):
    raise ValueError(
        f"Expected {len(proposal)} changed rows, found {changed_count}."
    )

if not experimental.loc[
    changed_mask, "Record_ID"
].isin(proposal["Record_ID"]).all():
    raise ValueError("Unexpected records were modified.")

unchanged_mask = ~changed_mask

if not train.loc[unchanged_mask].drop(
    columns=["Units_Sold"]
).reset_index(drop=True).equals(
    experimental.loc[unchanged_mask].drop(
        columns=["Units_Sold"]
    ).reset_index(drop=True)
):
    raise ValueError("Non-target columns or records changed.")

# Validate proposed quantities by Record_ID, not row position.
experimental_check = experimental.loc[
    changed_mask, ["Record_ID", "Units_Sold"]
].merge(
    proposal[["Record_ID", "Proposed_Units_Sold"]],
    on="Record_ID",
    how="inner",
    validate="one_to_one",
)

if len(experimental_check) != len(proposal):
    raise ValueError("Experimental proposal matching failed.")

if not np.isclose(
    experimental_check["Units_Sold"],
    experimental_check["Proposed_Units_Sold"],
).all():
    raise ValueError("Experimental quantities do not match proposal.")


# ============================================================
# SAVE SEPARATE OUTPUTS
# ============================================================

experimental.to_parquet(OUTPUT_PATH, index=False)
audit.to_csv(AUDIT_PATH, index=False)


# ============================================================
# RELOAD AND VERIFY SAVED FILE
# ============================================================

saved = pd.read_parquet(OUTPUT_PATH)

if len(saved) != len(train):
    raise ValueError("Saved dataset row count mismatch.")

if not saved["Record_ID"].equals(train["Record_ID"]):
    raise ValueError("Record order or IDs changed after saving.")

saved_changed = ~np.isclose(
    train["Units_Sold"].to_numpy(dtype=float),
    saved["Units_Sold"].to_numpy(dtype=float),
    equal_nan=True,
)

if int(saved_changed.sum()) != len(proposal):
    raise ValueError("Saved dataset failed changed-row verification.")

saved_check = saved.loc[
    saved_changed, ["Record_ID", "Units_Sold"]
].merge(
    proposal[["Record_ID", "Proposed_Units_Sold"]],
    on="Record_ID",
    how="inner",
    validate="one_to_one",
)

if len(saved_check) != len(proposal):
    raise ValueError("Saved proposal matching failed.")

if not np.isclose(
    saved_check["Units_Sold"],
    saved_check["Proposed_Units_Sold"],
).all():
    raise ValueError("Saved quantities do not match the proposal.")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== EXPERIMENTAL DATASET SUMMARY ==========")

print("Original rows:", len(train))
print("Experimental rows:", len(saved))
print("Proposed corrections:", len(proposal))
print("Actually modified rows:", int(saved_changed.sum()))
print("Unchanged rows:", len(saved) - int(saved_changed.sum()))

print(
    "Original quantity total:",
    round(train["Units_Sold"].sum(), 2),
)

print(
    "Experimental quantity total:",
    round(saved["Units_Sold"].sum(), 2),
)

print(
    "Total quantity reduction:",
    round(
        train["Units_Sold"].sum()
        - saved["Units_Sold"].sum(),
        2,
    ),
)

print("\n========== OUTPUT FILES ==========")
print("Experimental dataset:", OUTPUT_PATH)
print("Correction audit:", AUDIT_PATH)

print("\nVERIFICATION: PASS")
print("Original dataset was not modified.")
print("Experimental dataset is separate.")
