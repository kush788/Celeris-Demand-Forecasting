import pandas as pd

for path in [
    "data/processed/train_modeling_base.parquet",
    "data/processed/test_modeling_base.parquet",
]:
    df = pd.read_parquet(path)
    print("\n", path)
    print("Columns:")
    print(df.columns.tolist())
    print("\nSample:")
    print(df.head(2).to_string(index=False))
