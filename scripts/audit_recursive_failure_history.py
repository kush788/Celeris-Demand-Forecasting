import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED

CUTOFF = pd.Timestamp("2025-10-01")

PAIRS = [
    ("BSS-036", "India"),
    ("HYD-046", "Latin America"),
    ("ELA-017", "India"),
]

df = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)

df["Date"] = pd.to_datetime(df["Date"])

for sku, region in PAIRS:

    print("\n" + "=" * 85)
    print(f"{sku} | {region}")
    print("=" * 85)

    pair = df[
        (df["SKU_ID"] == sku) &
        (df["Region"] == region)
    ].sort_values("Date").copy()

    historical = pair[pair["Date"] <= CUTOFF].copy()
    validation = pair[
        pair["Date"].between("2025-11-01", "2026-10-01")
    ].copy()

    values = historical["Units_Sold"]

    print("\nHISTORICAL SUMMARY THROUGH OCTOBER 2025")
    print("Historical rows:", len(historical))
    print("Mean:", values.mean())
    print("Median:", values.median())
    print("Maximum:", values.max())
    print("Zero months:", int((values == 0).sum()))
    print("Zero percentage:", round((values == 0).mean() * 100, 2))
    print("Non-zero months:", int((values > 0).sum()))

    print("\nLAST 18 HISTORICAL MONTHS")
    print(
        historical[["Date", "Units_Sold"]]
        .tail(18)
        .to_string(index=False)
    )

    print("\nVALIDATION ACTUAL DEMAND")
    print(
        validation[["Date", "Units_Sold"]]
        .to_string(index=False)
    )

