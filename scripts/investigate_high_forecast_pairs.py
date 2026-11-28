import pandas as pd

forecast = pd.read_csv(
    "data/forecasts/celeris_final_demand_forecasts.csv",
    parse_dates=["Date"]
)

history = pd.read_parquet(
    "data/processed/train_modeling_base_bss036_experimental.parquet"
)

history["Date"] = pd.to_datetime(history["Date"])

pairs = [
    ("PTC-078", "Latin America"),
    ("BSS-080", "North America"),
    ("PTC-078", "Asia Pacific"),
    ("BSS-080", "Latin America"),
    ("BSS-008", "North America"),
]

for sku, region in pairs:
    print(f"\n{'='*75}")
    print(f"SKU: {sku} | REGION: {region}")
    print("="*75)

    h = history[
        (history["SKU_ID"] == sku) &
        (history["Region"] == region)
    ].sort_values("Date")

    f = forecast[
        (forecast["SKU_ID"] == sku) &
        (forecast["Region"] == region)
    ].sort_values("Date")

    print("\nHISTORICAL DEMAND:")
    if len(h):
        print(
            h[["Date", "Units_Sold"]]
            .tail(24)
            .to_string(index=False)
        )
        print("\nHistorical statistics:")
        print(h["Units_Sold"].describe().round(2).to_string())
    else:
        print("No historical records found.")

    print("\nFORECAST DEMAND:")
    print(
        f[["Date", "Forecast_Raw", "Units_Sold_Forecast"]]
        .to_string(index=False)
    )

    if len(f):
        print("\nForecast statistics:")
        print(f["Units_Sold_Forecast"].describe().round(2).to_string())

