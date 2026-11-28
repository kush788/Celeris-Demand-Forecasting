import pandas as pd
import numpy as np

PATHS = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

baseline = pd.read_csv(PATHS["Baseline"])
bss036 = pd.read_csv(PATHS["BSS036_Experimental"])
fallback = pd.read_csv("reports/cold_start_fallback_predictions.csv")

keys = ["Date", "SKU_ID", "Region"]

# Verify identical validation observations.
for name, path in PATHS.items():
    df = pd.read_csv(path)
    if len(df) != len(baseline):
        raise ValueError(f"{name}: row count differs")
    if not df[keys + ["Units_Sold"]].equals(
        baseline[keys + ["Units_Sold"]]
    ):
        raise ValueError(f"{name}: validation observations differ")

# Start with BSS036 forecasts.
hybrid = bss036[
    keys + ["Units_Sold", "Pair_Type", "Forecast"]
].copy()

hybrid = hybrid.rename(columns={"Forecast": "Hybrid_Forecast"})

# Attach peer-median forecasts for cold-start rows.
fallback = fallback[
    keys + ["Peer_Median_Fallback"]
].copy()

hybrid = hybrid.merge(
    fallback,
    on=keys,
    how="left",
    validate="one_to_one",
)

cold_mask = hybrid["Pair_Type"] == "COLD_START"

if hybrid.loc[cold_mask, "Peer_Median_Fallback"].isna().any():
    raise ValueError("Missing peer-median forecasts for cold-start rows")

hybrid.loc[cold_mask, "Hybrid_Forecast"] = hybrid.loc[
    cold_mask, "Peer_Median_Fallback"
]

hybrid["Forecast"] = hybrid["Hybrid_Forecast"]

# Calculate common metrics.
results = []

for model, df in {
    "Baseline": baseline,
    "Experimental_10X": pd.read_csv(PATHS["Experimental_10X"]),
    "BSS036_Experimental": bss036,
    "Hybrid": hybrid,
}.items():
    error = df["Forecast"] - df["Units_Sold"]
    actual_total = df["Units_Sold"].sum()

    results.append({
        "Model": model,
        "Rows": len(df),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "WAPE_pct": 100 * error.abs().sum() / actual_total,
        "Bias": error.sum(),
        "Bias_pct": 100 * error.sum() / actual_total,
    })

comparison = pd.DataFrame(results)

print("\n========== FINAL HYBRID BACKTEST COMPARISON ==========")
print(comparison.round(3).to_string(index=False))

print("\n========== HYBRID PAIR TYPE COUNTS ==========")
print(hybrid["Pair_Type"].value_counts().to_string())

print("\n========== HYBRID COLD-START METRICS ==========")
for pair_type, group in hybrid.groupby("Pair_Type"):
    error = group["Forecast"] - group["Units_Sold"]
    print(
        pair_type,
        "| Rows:", len(group),
        "| MAE:", round(error.abs().mean(), 3),
        "| RMSE:", round(np.sqrt((error ** 2).mean()), 3),
        "| WAPE:", round(
            100 * error.abs().sum() / group["Units_Sold"].sum(), 3
        ),
    )

hybrid.to_csv(
    "reports/global_xgb_hybrid_recursive_backtest.csv",
    index=False,
)

comparison.to_csv(
    "reports/hybrid_model_comparison.csv",
    index=False,
)

print("\nSaved:")
print("reports/global_xgb_hybrid_recursive_backtest.csv")
print("reports/hybrid_model_comparison.csv")
