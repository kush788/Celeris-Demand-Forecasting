import pandas as pd
from pathlib import Path

DATA = Path("data/processed")
CUTOFF = pd.Timestamp("2025-10-01")

train = pd.read_parquet(DATA / "train_modeling_base.parquet")
test = pd.read_parquet(DATA / "test_modeling_base.parquet")

train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

keys = ["SKU_ID", "Region"]

attributes = [
    # "Product_Family",
    "Customer_Name",
    # "Sales_Channel",
]

history = train[train["Date"] <= CUTOFF].copy()

latest = (
    history.sort_values("Date")
    .groupby(keys, as_index=False)
    .tail(1)
)

future = test[keys + attributes].drop_duplicates()

comparison = future.merge(
    latest[keys + attributes],
    on=keys,
    how="inner",
    suffixes=("_test", "_history"),
)

for col in attributes:
    mismatch = comparison[
        comparison[f"{col}_test"].fillna("<MISSING>")
        != comparison[f"{col}_history"].fillna("<MISSING>")
    ]

    print(f"\n{'=' * 80}")
    print(f"{col.upper()} — MISMATCH HISTORY")
    print("=" * 80)

    for _, row in mismatch.iterrows():
        sku = row["SKU_ID"]
        region = row["Region"]

        print(f"\n{sku} | {region}")
        print("Latest historical:", row[f"{col}_history"])
        print("Test value:", row[f"{col}_test"])

        rows = (
            history[
                (history["SKU_ID"] == sku)
                & (history["Region"] == region)
            ][["Date", col]]
            .drop_duplicates()
            .sort_values("Date")
        )

        print(rows.to_string(index=False))

print("\n========== HISTORY INSPECTION COMPLETE ==========")
