import numpy as np
import pandas as pd

df = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df[df["Pair_Type"] == "ESTABLISHED"].copy()

methods = {
    "Recursive": "Forecast",
    "Hybrid": "Hybrid_Forecast",
    "Historical_Median": "Historical_Median",
}

def calculate_metrics(actual, forecast):
    error = forecast - actual

    return {
        "Rows": len(actual),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) /
            np.sum(np.abs(actual)) * 100
        ),
        "Bias": np.sum(error),
    }

print("\n========== NEGATIVE TARGET IMPACT ==========")

negative = df["Units_Sold"] < 0

print("Established rows:", len(df))
print("Negative actuals:", negative.sum())
print("Non-negative actuals:", (~negative).sum())
print("Negative actual share:", round(negative.mean() * 100, 4), "%")
print(
    "Negative units total:",
    df.loc[negative, "Units_Sold"].sum()
)

for method, column in methods.items():
    print(f"\n========== {method} ==========")

    original = calculate_metrics(
        df["Units_Sold"].to_numpy(),
        df[column].to_numpy()
    )

    nonnegative = df.loc[~negative]

    sensitivity = calculate_metrics(
        nonnegative["Units_Sold"].to_numpy(),
        nonnegative[column].to_numpy()
    )

    comparison = pd.DataFrame(
        [original, sensitivity],
        index=["ORIGINAL_ALL_TARGETS", "EXCLUDING_NEGATIVE_TARGETS"]
    )

    print(comparison.round(4).to_string())

print("\n========== NEGATIVE ROWS BY ORIGIN ==========")

print(
    df.loc[negative]
    .groupby("Origin")
    .agg(
        Negative_Rows=("Units_Sold", "size"),
        Negative_Units=("Units_Sold", "sum"),
        Mean_Negative_Units=("Units_Sold", "mean"),
    )
    .round(2)
    .to_string()
)
