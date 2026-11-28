import pandas as pd
import numpy as np

FILES = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

all_results = []

for model, path in FILES.items():
    df = pd.read_csv(path)

    cold = df[df["Pair_Type"] == "COLD_START"].copy()

    cold["Error"] = cold["Forecast"] - cold["Units_Sold"]
    cold["AbsError"] = cold["Error"].abs()

    grouped = cold.groupby(["SKU_ID", "Region"]).agg(
        Rows=("Units_Sold", "size"),
        Actual_Total=("Units_Sold", "sum"),
        Forecast_Total=("Forecast", "sum"),
        Actual_Mean=("Units_Sold", "mean"),
        Forecast_Mean=("Forecast", "mean"),
        MAE=("AbsError", "mean"),
        Bias=("Error", "sum"),
    ).reset_index()

    grouped["Model"] = model
    all_results.append(grouped)

combined = pd.concat(all_results, ignore_index=True)

print("\n========== COLD-START PAIR DETAILS ==========")

for model in FILES:
    print(f"\n--- {model} ---")
    subset = combined[combined["Model"] == model].copy()
    subset = subset.sort_values("MAE", ascending=False)

    print(
        subset[
            [
                "SKU_ID",
                "Region",
                "Rows",
                "Actual_Total",
                "Forecast_Total",
                "Actual_Mean",
                "Forecast_Mean",
                "MAE",
                "Bias",
            ]
        ].round(2).to_string(index=False)
    )

# Compare the three models side by side for each pair.
mae_comparison = combined.pivot(
    index=["SKU_ID", "Region"],
    columns="Model",
    values="MAE",
)

print("\n========== PAIR-LEVEL MAE COMPARISON ==========")
print(mae_comparison.round(2).to_string())

combined.to_csv(
    "reports/cold_start_pair_details.csv",
    index=False,
)

mae_comparison.to_csv(
    "reports/cold_start_pair_mae_comparison.csv"
)

print("\nSaved:")
print("reports/cold_start_pair_details.csv")
print("reports/cold_start_pair_mae_comparison.csv")
