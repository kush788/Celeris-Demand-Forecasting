from pathlib import Path
import pandas as pd

print("\n========== AVAILABLE DATA FILES ==========")

for folder in [
    Path("data/raw"),
    Path("data/interim"),
    Path("data/processed"),
]:
    print(f"\n{folder}:")
    if folder.exists():
        for p in sorted(folder.glob("*")):
            print(p)
    else:
        print("Folder not found")

print("\n========== PARQUET SCHEMAS ==========")

for path in [
    Path("data/processed/train_modeling_base.parquet"),
    Path("data/processed/train_demand_features.parquet"),
    Path("data/processed/train_cleaned.parquet"),
]:
    if path.exists():
        sample = pd.read_parquet(path)
        print(f"\n{path}")
        print("Shape:", sample.shape)
        print("Columns:", sample.columns.tolist())

        if "Units_Sold" in sample.columns:
            negative = sample[sample["Units_Sold"] < 0]
            print("Negative Units_Sold:", len(negative))

            cols = [
                c for c in [
                    "Record_ID", "Date", "SKU_ID", "Region",
                    "Units_Sold", "Revenue_USD", "Unit_Price"
                ] if c in sample.columns
            ]
            print(negative[cols].head(10).to_string(index=False))

print("\n========== RAW CSV FILES ==========")

for path in Path("data").rglob("*.csv"):
    print(path)
