import pandas as pd

path = "reports/recursive_spike_actual_inputs.csv"
df = pd.read_csv(path, parse_dates=["Date"])

columns = [
    "Date",
    "Forecast_Raw",
    "Forecast",
    "demand_lag_1",
    "demand_lag_2",
    "demand_lag_3",
    "demand_lag_6",
    "demand_lag_12",
    "demand_rolling_mean_3",
    "demand_rolling_mean_6",
    "demand_rolling_mean_12",
    "demand_history_mean",
    "demand_history_count",
]

for (sku, region), group in df.groupby(
    ["SKU_ID", "Region"],
    sort=False,
):
    print("\n" + "=" * 110)
    print(f"{sku} | {region}")
    print("=" * 110)

    view = group[columns].copy()

    print(view.round(2).to_string(index=False))

print("\nSUCCESS: Recursive demand-feature summaries completed.")
