import pandas as pd

files = {
    "Modeling Base": "data/processed/train_modeling_base.parquet",
    "Standardized Data": "data/processed/train_standardized_candidate.parquet",
    "Cleaned Data": "data/processed/train_cleaned.parquet",
    "BSS036 Backtest": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

for name, path in files.items():
    print(f"\n========== {name} ==========")

    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    for col in [
        "SKU_ID",
        "Master_SKU_ID",
        "Product_Family",
        "Region",
        "Date",
    ]:
        if col in df.columns:
            print(f"\n{col} examples:")
            print(df[col].dropna().astype(str).drop_duplicates().head(12).tolist())
