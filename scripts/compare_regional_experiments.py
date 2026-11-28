import pandas as pd
import numpy as np

FILES = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

results = []

for model, path in FILES.items():
    df = pd.read_csv(path)

    df["Error"] = df["Forecast"] - df["Units_Sold"]
    df["AbsError"] = df["Error"].abs()
    df["SquaredError"] = df["Error"] ** 2

    grouped = df.groupby("Region").agg(
        Rows=("Units_Sold", "size"),
        Actual_Total=("Units_Sold", "sum"),
        Forecast_Total=("Forecast", "sum"),
        MAE=("AbsError", "mean"),
        Squared_Error=("SquaredError", "mean"),
        Absolute_Error=("AbsError", "sum"),
        Bias=("Error", "sum"),
    )

    grouped["RMSE"] = np.sqrt(grouped["Squared_Error"])
    grouped["WAPE_pct"] = (
        100 * grouped["Absolute_Error"] / grouped["Actual_Total"]
    )
    grouped["Bias_pct"] = (
        100 * grouped["Bias"] / grouped["Actual_Total"]
    )

    grouped["Model"] = model
    results.append(grouped.reset_index())

final = pd.concat(results, ignore_index=True)

print("\n========== REGIONAL MODEL PERFORMANCE ==========")

for metric in ["MAE", "RMSE", "WAPE_pct", "Bias_pct"]:
    print(f"\n--- {metric} ---")
    print(
        final.pivot(
            index="Region",
            columns="Model",
            values=metric
        ).round(2).to_string()
    )

final.to_csv("reports/regional_experiment_comparison.csv", index=False)

print("\nSaved: reports/regional_experiment_comparison.csv")
