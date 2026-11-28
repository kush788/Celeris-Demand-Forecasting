import pandas as pd

path = "data/forecasts/celeris_final_demand_forecasts.csv"
df = pd.read_csv(path)

print("========== FINAL FORECAST SCHEMA ==========")
print(df.dtypes.to_string())

print("\n========== SAMPLE FORECASTS ==========")
print(df.head(10).to_string(index=False))

print("\n========== FORECAST METHOD COUNTS ==========")
print(df["Forecast_Method"].value_counts().to_string())

print("\n========== FORECAST DISTRIBUTION ==========")
print(df["Units_Sold_Forecast"].describe().to_string())
