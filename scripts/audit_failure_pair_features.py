import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED

CUTOFF = pd.Timestamp("2025-10-01")

PAIRS = [
    ("BSS-036", "India"),
    ("HYD-046", "Latin America"),
]

df = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)

df["Date"] = pd.to_datetime(df["Date"])

# Identify features relevant to demand history and SKU-level aggregates.
keywords = (
    "demand", "lag", "rolling", "sku", "global",
    "history", "mean", "median", "zero"
)

feature_cols = [
    col for col in df.columns
    if any(word in col.lower() for word in keywords)
]

for sku, region in PAIRS:

    print("\n" + "=" * 95)
    print(f"{sku} | {region}")
    print("=" * 95)

    pair = df[
        (df["SKU_ID"] == sku) &
        (df["Region"] == region) &
        (df["Date"] <= CUTOFF)
    ].sort_values("Date")

    print("\nLATEST 6 HISTORICAL FEATURE ROWS")
    cols = ["Date", "Units_Sold"] + [
        c for c in feature_cols
        if c not in ["Date", "Units_Sold"]
    ]

    print(pair[cols].tail(6).to_string(index=False))

    print("\nSKU HISTORY BY REGION")
    sku_history = df[
        (df["SKU_ID"] == sku) &
        (df["Date"] <= CUTOFF)
    ]

    summary = (
        sku_history.groupby("Region")["Units_Sold"]
        .agg(["count", "mean", "median", "max"])
        .sort_values("mean", ascending=False)
    )

    print(summary.to_string())

