import re
import pandas as pd
from pathlib import Path

DATA = Path("data/processed")
CUTOFF = pd.Timestamp("2025-10-01")

train = pd.read_parquet(DATA / "train_modeling_base.parquet")
test = pd.read_parquet(DATA / "test_modeling_base.parquet")

ATTRIBUTES = [
    "Product_Family",
    "Customer_Name",
    "Sales_Channel",
]

KEYS = ["SKU_ID", "Region"]


def normalize(value):
    if pd.isna(value):
        return None
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

# Only use information available at the forecast cutoff.
history = train[train["Date"] <= CUTOFF].copy()
history = history.sort_values("Date")

# Last observed historical row for each SKU-region pair.
latest = history.groupby(KEYS, as_index=False).tail(1)

print("\n========== POINT-IN-TIME ATTRIBUTE COMPARISON ==========")
print("Forecast cutoff:", CUTOFF.date())
print("Historical pairs:", latest[KEYS].drop_duplicates().shape[0])
print("Test pairs:", test[KEYS].drop_duplicates().shape[0])

for col in ATTRIBUTES:
    print(f"\n{'=' * 65}")
    print(col)
    print("=" * 65)

    historical = latest[KEYS + [col]].rename(
        columns={col: "historical_value"}
    )

    future = (
        test[KEYS + [col]]
        .drop_duplicates()
        .rename(columns={col: "test_value"})
    )

    comparison = future.merge(
        historical,
        on=KEYS,
        how="left",
        indicator=True,
    )

    comparison["test_norm"] = comparison["test_value"].map(normalize)
    comparison["history_norm"] = comparison["historical_value"].map(normalize)

    comparison["match"] = (
        comparison["test_norm"] == comparison["history_norm"]
    )

    matched = comparison["_merge"] == "both"
    unmatched_history = comparison["_merge"] == "left_only"

    print("Test pairs:", len(comparison))
    print("Pairs with historical value:", int(matched.sum()))
    print("Pairs without historical value:", int(unmatched_history.sum()))
    print(
        "Pairs matching latest historical value:",
        int((comparison["match"] & matched).sum())
    )
    print(
        "Pairs differing from latest historical value:",
        int((~comparison["match"] & matched).sum())
    )

    comparable = int(matched.sum())
    if comparable:
        print(
            "Match rate among pairs with history:",
            round(comparison.loc[matched, "match"].mean() * 100, 2),
            "%"
        )

    mismatches = comparison.loc[
        matched & ~comparison["match"],
        KEYS + ["historical_value", "test_value"]
    ]

    if not mismatches.empty:
        print("\nFirst 20 mismatches:")
        print(mismatches.head(20).to_string(index=False))

print("\n========== COMPARISON COMPLETE ==========")
