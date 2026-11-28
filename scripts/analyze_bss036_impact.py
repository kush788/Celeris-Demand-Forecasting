import pandas as pd
import numpy as np

files = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

def calculate_metrics(df):
    error = df["Forecast"] - df["Units_Sold"]

    actual_total = df["Units_Sold"].sum()
    absolute_error = error.abs().sum()

    return {
        "Rows": len(df),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "WAPE_pct": (
            100 * absolute_error / actual_total
            if actual_total != 0 else np.nan
        ),
        "Bias": error.sum(),
        "Bias_pct": (
            100 * error.sum() / actual_total
            if actual_total != 0 else np.nan
        ),
    }

datasets = {
    name: pd.read_csv(path)
    for name, path in files.items()
}

segments = {
    "ALL_SKUS": lambda df: df,
    "BSS_036_ONLY": lambda df: df[df["SKU_ID"] == "BSS-036"],
    "OTHER_SKUS": lambda df: df[df["SKU_ID"] != "BSS-036"],
}

results = []

for segment_name, filter_function in segments.items():
    for model_name, df in datasets.items():
        subset = filter_function(df)
        metrics = calculate_metrics(subset)

        results.append({
            "Segment": segment_name,
            "Model": model_name,
            **metrics,
        })

result = pd.DataFrame(results)

print("\n========== IMPACT BY SKU SEGMENT ==========")

for segment in segments:
    print(f"\n--- {segment} ---")

    subset = result[result["Segment"] == segment]
    print(
        subset.drop(columns="Segment")
        .set_index("Model")
        .round(3)
        .to_string()
    )

output = "reports/bss036_impact_by_sku_segment.csv"
result.to_csv(output, index=False)

print(f"\nSaved: {output}")
