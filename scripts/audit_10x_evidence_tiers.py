
import pandas as pd
from demand_forecasting.utils.paths import REPORTS

SOURCE = REPORTS / "quantity_correction_candidates_10x_revenue_check.csv"
OUTPUT = REPORTS / "quantity_correction_candidates_10x_evidence_tiers.csv"

df = pd.read_csv(SOURCE)

strong = (
    (df["Recorded_to_Prior_Units"] >= 5) &
    df["Implied_to_Prior_Units"].between(0.5, 2.0) &
    df["Revenue_to_Prior_Revenue"].between(0.5, 2.0)
)

df["Evidence_Tier"] = "REQUIRES_INDIVIDUAL_REVIEW"
df.loc[strong, "Evidence_Tier"] = "STRONG_QUANTITY_SCALING_EVIDENCE"

df.to_csv(OUTPUT, index=False)

print("========== EVIDENCE TIER AUDIT ==========")
print("Total candidates:", len(df))
print("\nEvidence tiers:")
print(df["Evidence_Tier"].value_counts())

print("\nRatio ranges by evidence tier:")
print(
    df.groupby("Evidence_Tier")[
        [
            "Recorded_to_Prior_Units",
            "Implied_to_Prior_Units",
            "Revenue_to_Prior_Revenue",
        ]
    ].agg(["count", "median", "min", "max"]).round(3)
)

print("\nCases requiring individual review:")
print(
    df.loc[
        df["Evidence_Tier"] == "REQUIRES_INDIVIDUAL_REVIEW",
        [
            "Record_ID", "SKU_ID", "Date", "Region",
            "Recorded_to_Prior_Units",
            "Implied_to_Prior_Units",
            "Revenue_to_Prior_Revenue",
        ],
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT)
