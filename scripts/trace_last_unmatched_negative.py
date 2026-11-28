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

negative["Region_Normalized"] = (
    negative["Region"].astype(str).str.strip().str.upper().map(region_map)
)

clean["Region_Normalized"] = (
    clean["Region"].astype(str).str.strip().str.upper().map(region_map)
)

merged = negative.merge(
    clean[["Date", "SKU_ID", "Region_Normalized", "Record_ID",
           "Units_Sold", "Revenue_USD"]],
    on=["Date", "SKU_ID", "Region_Normalized"],
    how="left",
    suffixes=("_pred", "_source")
)

unmatched = merged[merged["Record_ID"].isna()]

print("\n========== UNMATCHED NEGATIVE OBSERVATION ==========")
print(
    unmatched[
        ["Date", "SKU_ID", "Region", "Region_Normalized",
         "Units_Sold_pred", "Forecast"]
    ].to_string(index=False)
)

print("\n========== CANDIDATES BY DATE AND SKU ==========")

if len(unmatched):
    for _, row in unmatched.iterrows():
        candidates = clean[
            (clean["Date"] == row["Date"]) &
            (clean["SKU_ID"] == row["SKU_ID"])
        ]

        print("\nPrediction:", row["Date"], row["SKU_ID"], row["Region"])
        print(
            candidates[
                ["Record_ID", "Region", "Units_Sold", "Revenue_USD"]
            ].to_string(index=False)
        )
