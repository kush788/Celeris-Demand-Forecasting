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

    required = ["SKU_ID", "Region", "Pair_Type", "Units_Sold", "Forecast"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df["Error"] = df["Forecast"] - df["Units_Sold"]
    df["AbsError"] = df["Error"].abs()
    df["SquaredError"] = df["Error"] ** 2

    grouped = df.groupby("Pair_Type").agg(
        Rows=("Units_Sold", "size"),
        Pairs=("SKU_ID", lambda x: df.loc[x.index, ["SKU_ID", "Region"]].drop_duplicates().shape[0]),
        Actual_Total=("Units_Sold", "sum"),
        Forecast_Total=("Forecast", "sum"),
        MAE=("AbsError", "mean"),
        Mean_Squared_Error=("SquaredError", "mean"),
        Absolute_Error=("AbsError", "sum"),
        Bias=("Error", "sum"),
    )

    grouped["RMSE"] = np.sqrt(grouped["Mean_Squared_Error"])
    grouped["WAPE_pct"] = np.where(
        grouped["Actual_Total"] != 0,
        100 * grouped["Absolute_Error"] / grouped["Actual_Total"],
        np.nan,
    )
    grouped["Bias_pct"] = np.where(
        grouped["Actual_Total"] != 0,
        100 * grouped["Bias"] / grouped["Actual_Total"],
        np.nan,
    )
    grouped["Model"] = model
    results.append(grouped.reset_index())

final = pd.concat(results, ignore_index=True)

print("\n========== COLD-START VS ESTABLISHED PERFORMANCE ==========")

for metric in ["Pairs", "Rows", "MAE", "RMSE", "WAPE_pct", "Bias_pct"]:
    print(f"\n--- {metric} ---")
    print(
        final.pivot(
            index="Pair_Type",
            columns="Model",
            values=metric,
        ).round(2).to_string()
    )

final.to_csv(
    "reports/cold_start_experiment_comparison.csv",
    index=False,
)

print("\nSaved: reports/cold_start_experiment_comparison.csv")
