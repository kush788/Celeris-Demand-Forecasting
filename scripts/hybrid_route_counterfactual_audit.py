import numpy as np
import pandas as pd

df = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)

df = df[df["Pair_Type"] == "ESTABLISHED"].copy()

df["Routing_Method"] = np.where(
    df["Zero_Rate"] <= 0.10,
    "HISTORICAL_MEDIAN",
    "RECURSIVE_XGBOOST"
)

def calculate_metrics(actual, forecast):
    error = forecast - actual

    return {
        "Rows": len(actual),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) /
            max(np.sum(np.abs(actual)), 1e-9) * 100
        ),
        "Bias": np.sum(error),
    }

print("\n========== COUNTERFACTUAL ROUTE COMPARISON ==========")

for origin in sorted(df["Origin"].unique()):

    origin_df = df[df["Origin"] == origin]

    for route in ["HISTORICAL_MEDIAN", "RECURSIVE_XGBOOST"]:

        group = origin_df[
            origin_df["Routing_Method"] == route
        ].copy()

        actual = group["Units_Sold"].to_numpy()
        recursive = group["Forecast"].to_numpy()
        median = group["Historical_Median"].to_numpy()

        valid = (
            np.isfinite(actual) &
            np.isfinite(recursive) &
            np.isfinite(median)
        )

        actual = actual[valid]
        recursive = recursive[valid]
        median = median[valid]

        print(f"\n{origin} | ASSIGNED ROUTE: {route}")
        print("Comparable rows:", len(actual))

        results = pd.DataFrame(
            [
                calculate_metrics(actual, recursive),
                calculate_metrics(actual, median),
            ],
            index=["RECURSIVE_XGBOOST", "HISTORICAL_MEDIAN"]
        )

        print(results.round(4).to_string())

print("\n========== AGGREGATE COUNTERFACTUAL COMPARISON ==========")

for route in ["HISTORICAL_MEDIAN", "RECURSIVE_XGBOOST"]:

    group = df[df["Routing_Method"] == route]

    actual = group["Units_Sold"].to_numpy()
    recursive = group["Forecast"].to_numpy()
    median = group["Historical_Median"].to_numpy()

    valid = (
        np.isfinite(actual) &
        np.isfinite(recursive) &
        np.isfinite(median)
    )

    actual = actual[valid]
    recursive = recursive[valid]
    median = median[valid]

    results = pd.DataFrame(
        [
            calculate_metrics(actual, recursive),
            calculate_metrics(actual, median),
        ],
        index=["RECURSIVE_XGBOOST", "HISTORICAL_MEDIAN"]
    )

    print(f"\nAssigned route: {route}")
    print(results.round(4).to_string())
