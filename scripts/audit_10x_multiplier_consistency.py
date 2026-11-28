
import pandas as pd
from demand_forecasting.utils.paths import REPORTS

INPUT = REPORTS / "quantity_correction_candidates_10x_evidence_tiers.csv"

df = pd.read_csv(INPUT)

numeric_cols = [
    "Recorded_Units",
    "Implied_Units",
    "Recorded_to_Prior_Units",
    "Implied_to_Prior_Units",
    "Revenue_to_Prior_Revenue",
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Recorded_to_Implied_Ratio"] = (
    df["Recorded_Units"] / df["Implied_Units"]
)

strong = df[
    df["Evidence_Tier"] == "STRONG_QUANTITY_SCALING_EVIDENCE"
].copy()

strong["Multiplier_Close_To_10"] = (
    strong["Recorded_to_Implied_Ratio"].between(9, 11)
)

strong["Year"] = pd.to_datetime(
    strong["Date"], errors="coerce"
).dt.year

print("========== MULTIPLIER CONSISTENCY ==========")
print("Strong cases:", len(strong))

print("\nRecorded / implied ratio summary:")
print(
    strong["Recorded_to_Implied_Ratio"]
    .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    .round(3)
)

print("\nCases with multiplier between 9x and 11x:")
print(strong["Multiplier_Close_To_10"].value_counts())

print("\n========== SKU + REGION CONSISTENCY ==========")

grouped = (
    strong.groupby(["SKU_ID", "Region"])
    .agg(
        Cases=("Record_ID", "count"),
        Median_Multiplier=("Recorded_to_Implied_Ratio", "median"),
        Min_Multiplier=("Recorded_to_Implied_Ratio", "min"),
        Max_Multiplier=("Recorded_to_Implied_Ratio", "max"),
    )
    .sort_values("Cases", ascending=False)
)

print(grouped.head(25).round(3).to_string())

print("\nSKU-region groups:", len(grouped))
print("Groups with 3+ cases:", (grouped["Cases"] >= 3).sum())

print("\n========== YEAR DISTRIBUTION ==========")
print(
    strong.groupby("Year")
    .agg(
        Cases=("Record_ID", "count"),
        Median_Multiplier=("Recorded_to_Implied_Ratio", "median"),
    )
    .round(3)
    .to_string()
)

output = REPORTS / "quantity_scaling_10x_multiplier_consistency.csv"
strong.to_csv(output, index=False)

print("\nSaved:", output)
