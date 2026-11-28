import pandas as pd

df = pd.read_csv("reports/cold_start_fallback_predictions.csv")

models = {
    "Baseline": "Baseline",
    "BSS036": "BSS036_Experimental",
    "Peer_Median": "Peer_Median_Fallback",
}

results = []

for (sku, region), group in df.groupby(["SKU_ID", "Region"]):
    row = {
        "SKU_ID": sku,
        "Region": region,
        "Rows": len(group),
        "Actual_Total": group["Units_Sold"].sum(),
    }

    for label, column in models.items():
        error = group[column] - group["Units_Sold"]
        row[f"{label}_MAE"] = error.abs().mean()
        row[f"{label}_Forecast_Total"] = group[column].sum()

    results.append(row)

comparison = pd.DataFrame(results)

comparison["Improvement_vs_Baseline_pct"] = (
    100
    * (comparison["Baseline_MAE"] - comparison["Peer_Median_MAE"])
    / comparison["Baseline_MAE"].replace(0, float("nan"))
)

comparison["Improvement_vs_BSS036_pct"] = (
    100
    * (comparison["BSS036_MAE"] - comparison["Peer_Median_MAE"])
    / comparison["BSS036_MAE"].replace(0, float("nan"))
)

comparison = comparison.sort_values(
    "Peer_Median_MAE",
    ascending=False,
)

print("\n========== PAIR-LEVEL FALLBACK PERFORMANCE ==========")
print(comparison.round(2).to_string(index=False))

print("\n========== FALLBACK WIN COUNTS ==========")
print(
    "Peer median better than baseline:",
    (comparison["Peer_Median_MAE"] < comparison["Baseline_MAE"]).sum(),
    "of", len(comparison),
)
print(
    "Peer median better than BSS036:",
    (comparison["Peer_Median_MAE"] < comparison["BSS036_MAE"]).sum(),
    "of", len(comparison),
)

comparison.to_csv(
    "reports/cold_start_pair_fallback_comparison.csv",
    index=False,
)

print("\nSaved: reports/cold_start_pair_fallback_comparison.csv")
