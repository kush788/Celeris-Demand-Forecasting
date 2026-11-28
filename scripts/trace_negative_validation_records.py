import pandas as pd

pred = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)
pred["Date"] = pd.to_datetime(pred["Date"])

negative = pred[pred["Units_Sold"] < 0].copy()

clean = pd.read_parquet("data/processed/train_cleaned.parquet")
clean["Date"] = pd.to_datetime(clean["Date"])

keys = ["Date", "SKU_ID", "Region"]

matched = negative.merge(
    clean,
    on=keys,
    how="left",
    suffixes=("_prediction", "_cleaned"),
    validate="many_to_one"
)

print("\n========== SOURCE MATCH ==========")
print("Negative prediction rows:", len(negative))
print("Matched cleaned records:", matched["Record_ID"].notna().sum())
print("Unmatched rows:", matched["Record_ID"].isna().sum())

print("\n========== NEGATIVE TRANSACTION DETAILS ==========")

cols = [
    "Date", "SKU_ID", "Region", "Record_ID",
    "Units_Sold_prediction", "Units_Sold_cleaned",
    "Unit_Price_USD", "Revenue_USD",
    "Customer_Name", "Sales_Channel",
    "Product_Family", "Business_Unit"
]
cols = [c for c in cols if c in matched.columns]

print(
    matched[cols]
    .sort_values("Units_Sold_prediction")
    .head(40)
    .to_string(index=False)
)

print("\n========== SIGN AND PRICE CHECK ==========")

matched["Revenue_per_Unit"] = (
    matched["Revenue_USD"] / matched["Units_Sold_cleaned"]
)

print("Negative units:", (matched["Units_Sold_cleaned"] < 0).sum())
print("Negative revenue:", (matched["Revenue_USD"] < 0).sum())
print("Positive revenue with negative units:",
      ((matched["Units_Sold_cleaned"] < 0) &
       (matched["Revenue_USD"] > 0)).sum())
print("Negative revenue with negative units:",
      ((matched["Units_Sold_cleaned"] < 0) &
       (matched["Revenue_USD"] < 0)).sum())

print("\nRevenue per unit summary:")
print(matched["Revenue_per_Unit"].describe().to_string())

print("\n========== RAW TRAIN SCHEMA ==========")

raw = pd.read_csv("data/raw/train.csv")
print("Raw shape:", raw.shape)
print("Raw columns:", raw.columns.tolist())

if "Record_ID" in raw.columns:
    raw_matches = matched.merge(
        raw,
        on="Record_ID",
        how="left",
        suffixes=("_cleaned", "_raw")
    )

    print("\n========== CLEANED VS RAW ==========")
    raw_cols = [
        c for c in raw_matches.columns
        if c == "Record_ID" or
        c.endswith("_raw") or
        c in ["Date", "SKU_ID", "Region"]
    ]
    print(
        raw_matches[raw_cols]
        .sort_values("Units_Sold_prediction")
        .head(25)
        .to_string(index=False)
    )
