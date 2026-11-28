import pandas as pd

from demand_forecasting.utils.paths import REPORTS

path = REPORTS / "recursive_vs_frozen_validation.csv"
df = pd.read_csv(path)

print("COLUMNS:")
print(df.columns.tolist())

print("\nSAMPLE ROWS:")
print(df.head(5).to_string(index=False))

print("\nTARGET PAIRS:")
pairs = [
    ("BSS-036", "India"),
    ("HYD-046", "Latin America"),
]

for sku, region in pairs:
    subset = df[
        (df["SKU_ID"] == sku) &
        (df["Region"] == region)
    ]
    print(f"\n{sku} | {region} | rows: {len(subset)}")
    print(subset.to_string(index=False))

