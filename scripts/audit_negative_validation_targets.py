import pandas as pd

df = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

negative = df[df["Units_Sold"] < 0].copy()

print("\n========== NEGATIVE TARGET SUMMARY ==========")

print("\nBy origin:")
print(negative.groupby("Origin").size().to_string())

print("\nBy SKU:")
print(
    negative.groupby("SKU_ID")
    .agg(
        Rows=("Units_Sold", "size"),
        Total_Units=("Units_Sold", "sum"),
        Minimum=("Units_Sold", "min"),
    )
    .sort_values("Rows", ascending=False)
    .head(20)
    .to_string()
)

print("\nBy region:")
print(
    negative.groupby("Region")
    .agg(
        Rows=("Units_Sold", "size"),
        Total_Units=("Units_Sold", "sum"),
    )
    .sort_values("Rows", ascending=False)
    .to_string()
)

print("\nBy validation month:")
print(
    negative.groupby(negative["Date"].dt.to_period("M"))
    .agg(
        Rows=("Units_Sold", "size"),
        Total_Units=("Units_Sold", "sum"),
        Minimum=("Units_Sold", "min"),
    )
    .to_string()
)

print("\nSample negative observations:")
print(
    negative[
        ["Date", "SKU_ID", "Region", "Units_Sold", "Forecast", "Origin"]
    ]
    .sort_values("Units_Sold")
    .head(30)
    .to_string(index=False)
)
