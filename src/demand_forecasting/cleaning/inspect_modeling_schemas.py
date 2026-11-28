
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


files = [
    "train_standardized_candidate.parquet",
    "stockouts_normalized.parquet",
]

for filename in files:
    path = DATA_PROCESSED / filename
    df = pd.read_parquet(path)

    print(f"\n========== {filename} ==========")
    print("Shape:", df.shape)

    print("\nColumns:")
    for column in df.columns:
        print(f"- {column}: {df[column].dtype}")

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum().to_string())
