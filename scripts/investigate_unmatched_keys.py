import pandas as pd

targets = [
    ("2024-07-01", "PTC-018", "India"),
    ("2025-05-01", "CSS-074", "Europe"),
    ("2025-06-01", "HYD-061", "India"),
    ("2026-07-01", "THM-011", "Asia Pacific"),
    ("2026-10-01", "HYD-024", "Middle East & Africa"),
]

raw = pd.read_csv("data/raw/train.csv")
raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")

clean = pd.read_parquet("data/processed/train_cleaned.parquet")
clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")

for date, sku, expected_region in targets:
    date = pd.Timestamp(date)

    print("\n" + "=" * 90)
    print(f"TARGET: {date.date()} | {sku} | {expected_region}")

    for name, df in [("RAW", raw), ("CLEANED", clean)]:
        candidates = df[
            (df["Date"] == date) &
            (df["SKU_ID"].astype(str).str.strip().str.upper() == sku)
        ]

        print(f"\n{name} candidates by Date + SKU: {len(candidates)}")

        cols = [
            c for c in [
                "Record_ID", "Date", "SKU_ID", "Region",
                "Units_Sold", "Unit_Price_USD", "Revenue_USD"
            ] if c in candidates.columns
        ]

        print(candidates[cols].to_string(index=False))

print("\n========== SKU EXISTENCE CHECK ==========")

for _, sku, _ in targets:
    print(
        sku,
        "| raw rows:", (raw["SKU_ID"].astype(str).str.strip().str.upper() == sku).sum(),
        "| cleaned rows:", (clean["SKU_ID"].astype(str).str.strip().str.upper() == sku).sum()
    )
