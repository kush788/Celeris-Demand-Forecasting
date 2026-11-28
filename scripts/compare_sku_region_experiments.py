import pandas as pd
import numpy as np

paths = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

keys = ["SKU_ID", "Region", "Pair_Type"]
frames = []

for name, path in paths.items():
    df = pd.read_csv(path)

    df["Error"] = df["Forecast"] - df["Units_Sold"]
    df["AbsError"] = df["Error"].abs()
    df["SqError"] = df["Error"] ** 2

    grouped = (
        df.groupby(keys)
        .agg(
            Rows=("Units_Sold", "size"),
            MAE=("AbsError", "mean"),
            RMSE=("SqError", lambda x: np.sqrt(x.mean())),
            Bias=("Error", "sum"),
            Actual_Total=("Units_Sold", "sum"),
            AbsError_Total=("AbsError", "sum"),
        )
        .reset_index()
    )

    grouped["WAPE_pct"] = (
        100 * grouped["AbsError_Total"]
        / grouped["Actual_Total"].replace(0, np.nan)
    )

    metrics = ["Rows", "MAE", "RMSE", "Bias", "WAPE_pct"]
    grouped = grouped.rename(
        columns={col: f"{col}_{name}" for col in metrics}
    )

    frames.append(grouped)

result = frames[0].merge(frames[1], on=keys)
result = result.merge(frames[2], on=keys)

result["MAE_Improvement_vs_Baseline"] = (
    result["MAE_Baseline"] - result["MAE_BSS036_Experimental"]
)

result["WAPE_Improvement_vs_Baseline"] = (
    result["WAPE_pct_Baseline"] - result["WAPE_pct_BSS036_Experimental"]
)

print("SKU-REGION PAIRS:", len(result))

print("\n========== PAIR-LEVEL IMPROVEMENT COUNTS ==========")
print(
    "BSS036 MAE better than baseline:",
    (result["MAE_BSS036_Experimental"] < result["MAE_Baseline"]).sum()
)
print(
    "BSS036 MAE better than 10X:",
    (result["MAE_BSS036_Experimental"] < result["MAE_Experimental_10X"]).sum()
)
print(
    "BSS036 WAPE better than baseline:",
    (result["WAPE_pct_BSS036_Experimental"] < result["WAPE_pct_Baseline"]).sum()
)
print(
    "BSS036 WAPE better than 10X:",
    (result["WAPE_pct_BSS036_Experimental"] < result["WAPE_pct_Experimental_10X"]).sum()
)

print("\n========== RESULTS BY PAIR TYPE ==========")
print(
    result.groupby("Pair_Type")
    .agg(
        Pairs=("SKU_ID", "size"),
        Baseline_MAE=("MAE_Baseline", "mean"),
        BSS036_MAE=("MAE_BSS036_Experimental", "mean"),
        Baseline_WAPE=("WAPE_pct_Baseline", "mean"),
        BSS036_WAPE=("WAPE_pct_BSS036_Experimental", "mean"),
    )
    .round(2)
    .to_string()
)

display_cols = keys + [
    "MAE_Baseline",
    "MAE_BSS036_Experimental",
    "MAE_Improvement_vs_Baseline",
]

print("\n========== TOP 10 PAIRS BY MAE IMPROVEMENT ==========")
print(
    result.nlargest(10, "MAE_Improvement_vs_Baseline")[display_cols]
    .round(2).to_string(index=False)
)

print("\n========== 10 PAIRS WITH LARGEST MAE REGRESSION ==========")
print(
    result.nsmallest(10, "MAE_Improvement_vs_Baseline")[display_cols]
    .round(2).to_string(index=False)
)

output = "reports/sku_region_experiment_comparison.csv"
result.to_csv(output, index=False)

print(f"\nSaved: {output}")
