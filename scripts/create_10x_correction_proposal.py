
import pandas as pd
from demand_forecasting.utils.paths import REPORTS, DATA_RAW

EVIDENCE_FILE = (
    REPORTS / "quantity_correction_candidates_10x_evidence_tiers.csv"
)
RAW_FILE = DATA_RAW / "train.csv"
OUTPUT_FILE = (
    REPORTS / "quantity_scaling_10x_correction_proposal.csv"
)

evidence = pd.read_csv(EVIDENCE_FILE)
raw = pd.read_csv(RAW_FILE)

# Select only the 185 strong-evidence candidates.
strong = evidence[
    evidence["Evidence_Tier"] == "STRONG_QUANTITY_SCALING_EVIDENCE"
].copy()

strong["Record_ID"] = strong["Record_ID"].astype(str)
raw["Record_ID"] = raw["Record_ID"].astype(str)

# Validate raw source records before deduplicating.
raw_matches = raw[raw["Record_ID"].isin(strong["Record_ID"])].copy()

duplicate_ids = (
    raw_matches["Record_ID"]
    .value_counts()
    .loc[lambda counts: counts > 1]
    .index
)

for record_id in duplicate_ids:
    rows = raw_matches[
        raw_matches["Record_ID"] == record_id
    ]

    if len(rows.drop_duplicates()) != 1:
        raise ValueError(
            f"Conflicting raw duplicates found: {record_id}"
        )

# Exact duplicate rows are collapsed for proposal purposes only.
raw_unique = raw_matches.drop_duplicates(
    subset=["Record_ID"],
    keep="first"
)

if raw_unique["Record_ID"].nunique() != len(strong):
    raise ValueError("Candidate-to-raw record count mismatch")

# Preserve original source quantities and metadata.
proposal = raw_unique.merge(
    strong[
        [
            "Record_ID",
            "Implied_Units",
            "Evidence_Tier",
            "Recorded_to_Prior_Units",
            "Implied_to_Prior_Units",
            "Revenue_to_Prior_Revenue",
        ]
    ],
    on="Record_ID",
    how="inner",
    validate="one_to_one",
)

proposal["Original_Units_Sold"] = pd.to_numeric(
    proposal["Units_Sold"], errors="coerce"
)

proposal["Proposed_Units_Sold"] = pd.to_numeric(
    proposal["Implied_Units"], errors="coerce"
)

proposal["Proposed_Multiplier"] = (
    proposal["Original_Units_Sold"]
    / proposal["Proposed_Units_Sold"]
)

proposal["Correction_Status"] = "PROPOSED_NOT_APPLIED"

proposal["Proposal_Reason"] = (
    "Exact 10x recorded-to-implied ratio; "
    "historical quantity, price and revenue evidence supports review"
)

# Final safety checks.
if len(proposal) != 185:
    raise ValueError(f"Expected 185 rows, got {len(proposal)}")

import numpy as np

multipliers = proposal["Proposed_Multiplier"].dropna()

if not np.isclose(
    multipliers,
    10.0,
    rtol=1e-9,
    atol=1e-9
).all():
    print("Multiplier deviations:")
    print(
        proposal.loc[
            ~np.isclose(
                proposal["Proposed_Multiplier"],
                10.0,
                rtol=1e-9,
                atol=1e-9
            ),
            ["Record_ID", "Original_Units_Sold",
             "Proposed_Units_Sold", "Proposed_Multiplier"]
        ].to_string(index=False)
    )
    raise ValueError("Some proposed multipliers are not approximately 10")

print(
    "Maximum absolute deviation from 10:",
    (multipliers - 10.0).abs().max()
)
if not (
    proposal["Original_Units_Sold"] !=
    proposal["Proposed_Units_Sold"]
).all():
    raise ValueError("Unexpected unchanged proposed quantity")

proposal.to_csv(OUTPUT_FILE, index=False)

print("========== CORRECTION PROPOSAL ==========")
print("Proposal rows:", len(proposal))
print("Unique Record IDs:", proposal["Record_ID"].nunique())
print("Original quantity total:",
      proposal["Original_Units_Sold"].sum())
print("Proposed quantity total:",
      proposal["Proposed_Units_Sold"].sum())
print("All proposed multipliers:",
      proposal["Proposed_Multiplier"].value_counts().to_dict())
print("Status:",
      proposal["Correction_Status"].value_counts().to_dict())

print("\nSample:")
print(
    proposal[
        [
            "Record_ID",
            "SKU_ID",
            "Units_Sold",
            "Proposed_Units_Sold",
            "Proposed_Multiplier",
            "Correction_Status",
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)
print("\nOriginal raw data was not modified.")
