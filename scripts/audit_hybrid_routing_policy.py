import numpy as np
import pandas as pd

PATH = "reports/rolling_origin_final_policy_predictions.csv"
THRESHOLD = 0.10

df = pd.read_csv(PATH)
df["Date"] = pd.to_datetime(df["Date"])

print("\n========== AVAILABLE COLUMNS ==========")
print(df.columns.tolist())

required = [
    "Origin", "Pair_Type", "SKU_ID", "Region",
    "Units_Sold", "Forecast", "Hybrid_Forecast",
    "Historical_Median", "Zero_Rate"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["Routing_Method"] = np.where(
    (df["Pair_Type"] == "ESTABLISHED") &
    (df["Zero_Rate"] <= THRESHOLD),
    "HISTORICAL_MEDIAN",
    "RECURSIVE_XGBOOST"
)

df["Forecast_Error"] = (
    df["Hybrid_Forecast"] - df["Units_Sold"]
)

def metrics(group):
    actual = group["Units_Sold"].to_numpy()
    forecast = group["Hybrid_Forecast"].to_numpy()
    error = forecast - actual

    return pd.Series({
        "Rows": len(group),
        "SKU_Region_Pairs": group[
            ["SKU_ID", "Region"]
        ].drop_duplicates().shape[0],
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) /
            max(np.sum(np.abs(actual)), 1e-9) * 100
        ),
        "Bias": np.sum(error),
    })

print("\n========== ROUTING DISTRIBUTION BY ORIGIN ==========")

distribution = (
    df.groupby(["Origin", "Pair_Type", "Routing_Method"])
    .agg(
        Rows=("Units_Sold", "size"),
        SKU_Region_Pairs=("SKU_ID", "nunique"),
        Mean_Zero_Rate=("Zero_Rate", "mean"),
        Min_Zero_Rate=("Zero_Rate", "min"),
        Max_Zero_Rate=("Zero_Rate", "max"),
    )
    .round(4)
)

print(distribution.to_string())

print("\n========== OVERALL ROUTING DISTRIBUTION ==========")

overall = (
    df.groupby(["Pair_Type", "Routing_Method"])
    .agg(
        Rows=("Units_Sold", "size"),
        SKU_Region_Pairs=("SKU_ID", "nunique"),
        Mean_Zero_Rate=("Zero_Rate", "mean"),
        Min_Zero_Rate=("Zero_Rate", "min"),
        Max_Zero_Rate=("Zero_Rate", "max"),
    )
    .round(4)
)

print(overall.to_string())

print("\n========== HYBRID PERFORMANCE BY ROUTE ==========")

for (origin, pair_type, route), group in df.groupby(
    ["Origin", "Pair_Type", "Routing_Method"]
):
    result = metrics(group)

    print(
        f"\n{origin} | {pair_type} | {route}"
    )
    print(result.round(4).to_string())

print("\n========== ROUTING THRESHOLD CHECK ==========")

established = df[df["Pair_Type"] == "ESTABLISHED"]

print("Threshold:", THRESHOLD)
print(
    "Established rows routed to median:",
    (established["Zero_Rate"] <= THRESHOLD).sum()
)
print(
    "Established rows routed to recursive:",
    (established["Zero_Rate"] > THRESHOLD).sum()
)
print(
    "Cold-start rows:",
    (df["Pair_Type"] == "COLD_START").sum()
)
