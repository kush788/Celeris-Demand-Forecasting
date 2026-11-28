import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED

df = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)

df["Date"] = pd.to_datetime(df["Date"])

CUTOFF = pd.Timestamp("2025-10-01")

for sku, region in [
    ("BSS-036", "India"),
    ("HYD-046", "Latin America"),
    ("ELA-017", "India"),
]:

    print("\n" + "=" * 90)
    print(f"{sku} | {region}")
    print("=" * 90)

    sku_data = df[df["SKU_ID"] == sku].copy()

    pair = sku_data[sku_data["Region"] == region].copy()

    before_cutoff = pair[pair["Date"] <= CUTOFF]
    after_cutoff = pair[pair["Date"] > CUTOFF]

    print("\nPAIR COVERAGE")
    print("Total rows:", len(pair))
    print("Rows through cutoff:", len(before_cutoff))
    print("Rows after cutoff:", len(after_cutoff))

    if len(pair):
        print("First date:", pair["Date"].min())
        print("Last date:", pair["Date"].max())

    print("\nSKU HISTORY IN OTHER REGIONS THROUGH CUTOFF")

    other_regions = sku_data[
        (sku_data["Region"] != region) &
        (sku_data["Date"] <= CUTOFF)
    ]

    if len(other_regions):
        summary = (
            other_regions.groupby("Region")["Units_Sold"]
            .agg(["count", "mean", "median", "max"])
            .sort_values("count", ascending=False)
        )
        print(summary.to_string())
    else:
        print("No other-region history found.")

    print("\nPAIR ROWS AFTER CUTOFF")
    print(
        pair[pair["Date"] > CUTOFF][["Date", "Units_Sold"]]
        .head(20)
        .to_string(index=False)
    )

