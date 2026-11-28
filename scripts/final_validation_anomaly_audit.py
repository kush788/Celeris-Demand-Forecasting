import pandas as pd
import numpy as np

RECORDS = [
    ("THM-032", "Asia Pacific", "2025-11-01", 10700),
    ("ELA-028", "Latin America", "2026-04-01", 6900),
    ("PMP-018", "Europe", "2026-05-01", 5100),
    ("BSS-076", "Latin America", "2026-03-01", 4400),
]

CUTOFF = pd.Timestamp("2025-10-01")

path = "data/processed/train_standardized_candidate.parquet"
df = pd.read_parquet(path)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

results = []

for sku, region, date, recorded_units in RECORDS:
    target_date = pd.Timestamp(date)

    history = df[
        (df["SKU_ID"] == sku)
        & (df["Region"] == region)
        & (df["Date"] < target_date)
        & (df["Date"] <= CUTOFF)
        & (df["Units_Sold"].notna())
        & (df["Units_Sold"] >= 0)
    ].sort_values("Date")

    current = df[
        (df["SKU_ID"] == sku)
        & (df["Region"] == region)
        & (df["Date"] == target_date)
    ]

    if current.empty:
        print(f"\nMISSING RECORD: {sku} | {region} | {date}")
        continue

    row = current.iloc[0]

    median_units = history["Units_Sold"].median()
    median_price = history["Unit_Price_USD"].median()

    price = row.get("Unit_Price_USD", np.nan)
    revenue = row.get("Revenue_USD", np.nan)

    implied_units = (
        revenue / price
        if pd.notna(revenue) and pd.notna(price) and price > 0
        else np.nan
    )

    results.append({
        "SKU_ID": sku,
        "Region": region,
        "Date": date,
        "Record_ID": row.get("Record_ID", None),
        "Recorded_Units": row["Units_Sold"],
        "Historical_Records": len(history),
        "Historical_Median_Units": median_units,
        "Historical_Min_Units": history["Units_Sold"].min(),
        "Historical_Max_Units": history["Units_Sold"].max(),
        "Unit_Price": price,
        "Historical_Median_Price": median_price,
        "Revenue": revenue,
        "Implied_Units": implied_units,
        "Recorded_to_History_Ratio": (
            row["Units_Sold"] / median_units
            if pd.notna(median_units) and median_units > 0
            else np.nan
        ),
        "Implied_to_History_Ratio": (
            implied_units / median_units
            if pd.notna(implied_units) and pd.notna(median_units)
            and median_units > 0
            else np.nan
        ),
    })

result = pd.DataFrame(results)

print("\n========== FINAL VALIDATION ANOMALY AUDIT ==========")
print(result.round(3).to_string(index=False))

output = "reports/final_validation_anomaly_audit.csv"
result.to_csv(output, index=False)

print(f"\nSaved: {output}")
