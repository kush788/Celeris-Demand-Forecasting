import pandas as pd

raw = pd.read_csv("data/raw/train.csv")
raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")

targets = [
    ("2024-07-01", "PTC-018", "India"),
    ("2025-05-01", "CSS-074", "Europe"),
    ("2025-06-01", "HYD-061", "India"),
    ("2026-07-01", "THM-011", "Asia Pacific"),
    ("2026-10-01", "HYD-024", "Middle East & Africa"),
]

print("\n========== DIRECT RAW LOOKUP ==========")

for date, sku, region in targets:
    date = pd.Timestamp(date)

    rows = raw[
        (raw["Date"] == date) &
        (raw["SKU_ID"] == sku) &
        (raw["Region"] == region)
    ]

    print(f"\n{date.date()} | {sku} | {region}")
    print("Matching raw rows:", len(rows))

    cols = [
        "Record_ID", "Date", "SKU_ID", "Region",
        "Units_Sold", "Unit_Price_USD", "Revenue_USD",
        "Customer_Name", "Sales_Channel"
    ]
    print(rows[cols].to_string(index=False))

print("\n========== DUPLICATE RECORD_ID AUDIT ==========")

duplicate_ids = raw[
    raw["Record_ID"].duplicated(keep=False)
].sort_values("Record_ID")

print("Rows with duplicated Record_ID:", len(duplicate_ids))
print("Distinct duplicated IDs:", duplicate_ids["Record_ID"].nunique())

if len(duplicate_ids):
    print(
        duplicate_ids[
            [
                "Record_ID", "Date", "SKU_ID", "Region",
                "Units_Sold", "Unit_Price_USD", "Revenue_USD"
            ]
        ].head(40).to_string(index=False)
    )

print("\n========== CLEANED RECORD_ID UNIQUENESS ==========")

clean = pd.read_parquet("data/processed/train_cleaned.parquet")

print("Cleaned rows:", len(clean))
print("Unique Record_IDs:", clean["Record_ID"].nunique())
print("Duplicate cleaned IDs:", clean["Record_ID"].duplicated().sum())
