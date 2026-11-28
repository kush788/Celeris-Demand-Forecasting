import pandas as pd

paths = [
    "reports/recursive_spike_actual_inputs.csv",
    "data/processed/test_demand_features_final_bss036.parquet",
]

for path in paths:
    print("\n" + "=" * 90)
    print(path)

    if path.endswith(".csv"):
        df = pd.read_csv(path, nrows=2)
    else:
        df = pd.read_parquet(path)

    print("Shape:", df.shape)
    print("Launch_Date exists:", "Launch_Date" in df.columns)
    print("Columns:", df.columns.tolist())

