import pandas as pd

pred = pd.read_csv("reports/rolling_origin_final_policy_predictions.csv")
pred["Date"] = pd.to_datetime(pred["Date"])

negative = pred[pred["Units_Sold"] < 0].copy()

clean = pd.read_parquet("data/processed/train_cleaned.parquet")
clean["Date"] = pd.to_datetime(clean["Date"])

keys = ["Date", "SKU_ID", "Region"]

matched = negative.merge(
    clean,
    on=keys,
    how="left",
    suffixes=("_pred", "_clean"),
    indicator=True,
    validate="many_to_one"
)

unmatched = matched[matched["_merge"] == "left_only"]

print("\n========== FIVE UNMATCHED ROWS ==========")
print(
    unmatched[
        ["Date", "SKU_ID", "Region", "Units_Sold_pred",
         "Forecast", "Origin"]
    ].to_string(index=False)
)

print("\n========== RAW RECORD VERIFICATION ==========")

raw = pd.read_csv("data/raw/train.csv")

matched_records = matched[
    matched["Record_ID"].notna()
].copy()

raw_check = matched_records.merge(
    raw[[
        "Record_ID", "Units_Sold", "Unit_Price_USD",
        "Revenue_USD", "Date", "SKU_ID", "Region"
    ]],
    on="Record_ID",
    how="left",
    suffixes=("_clean", "_raw"),
    validate="one_to_one"
)

print("Matched cleaned records:", len(matched_records))
print("Matched raw records:", raw_check["Units_Sold_raw"].notna().sum())

print("\nRaw vs cleaned value mismatches:")
for col in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
    clean_col = f"{col}_clean"
    raw_col = f"{col}_raw"

    if clean_col in raw_check.columns and raw_col in raw_check.columns:
        mismatch = (
            raw_check[clean_col].notna() &
            raw_check[raw_col].notna() &
            (raw_check[clean_col] != raw_check[raw_col])
        )
        print(f"{col}: {mismatch.sum()}")

print("\nSample raw records:")
print(
    raw_check[[
        "Record_ID", "Date_raw", "SKU_ID_raw", "Region_raw",
        "Units_Sold_clean", "Units_Sold_raw",
        "Unit_Price_USD_clean", "Unit_Price_USD_raw",
        "Revenue_USD_clean", "Revenue_USD_raw"
    ]].head(15).to_string(index=False)
)
