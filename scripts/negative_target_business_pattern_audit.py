import pandas as pd

pred = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)
pred["Date"] = pd.to_datetime(pred["Date"])

negative = pred[
    (pred["Pair_Type"] == "ESTABLISHED") &
    (pred["Units_Sold"] < 0)
].copy()

clean = pd.read_parquet("data/processed/train_cleaned.parquet")
clean["Date"] = pd.to_datetime(clean["Date"])

keys = ["Date", "SKU_ID"]
negative["Region_Normalized"] = (
    negative["Region"].astype(str).str.strip().str.upper()
)

region_map = {
    "INDIA": "INDIA",
    "EUROPE": "EUROPE",
    "EU": "EUROPE",
    "APAC": "ASIA PACIFIC",
    "ASIA PACIFIC": "ASIA PACIFIC",
    "MEA": "MIDDLE EAST & AFRICA",
    "MIDDLE EAST & AFRICA": "MIDDLE EAST & AFRICA",
    "NORTH AMERICA": "NORTH AMERICA",
    "LATIN AMERICA": "LATIN AMERICA",
}

negative["Region_Normalized"] = negative["Region_Normalized"].map(
    region_map
)

clean["Region_Normalized"] = (
    clean["Region"].astype(str).str.strip().str.upper()
)

enriched = negative.merge(
    clean,
    left_on=["Date", "SKU_ID", "Region_Normalized"],
    right_on=["Date", "SKU_ID", "Region_Normalized"],
    how="left",
    suffixes=("_pred", "_source"),
    validate="one_to_one"
)

print("\n========== ENRICHMENT CHECK ==========")
print("Negative observations:", len(negative))
print("Matched source records:", enriched["Record_ID"].notna().sum())

for col in ["Customer_Name", "Sales_Channel", "Product_Family"]:
    print(f"\n========== {col} ==========")
    print(
        enriched.groupby(col, dropna=False)
        .agg(
            Rows=("Units_Sold_pred", "size"),
            Negative_Units=("Units_Sold_pred", "sum"),
        )
        .sort_values("Rows", ascending=False)
        .to_string()
    )

print("\n========== CUSTOMER-CHANNEL COMBINATIONS ==========")
print(
    enriched.groupby(
        ["Customer_Name", "Sales_Channel"],
        dropna=False
    )
    .agg(
        Rows=("Units_Sold_pred", "size"),
        Negative_Units=("Units_Sold_pred", "sum"),
    )
    .sort_values("Rows", ascending=False)
    .head(20)
    .to_string()
)
