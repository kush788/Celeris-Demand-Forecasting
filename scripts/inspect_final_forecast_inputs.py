import pandas as pd

df = pd.read_csv("data/forecasts/planned_cold_start_forecasts.csv")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nData types:")
print(df.dtypes.to_string())
print("\nSample:")
print(df.head(5).to_string(index=False))
