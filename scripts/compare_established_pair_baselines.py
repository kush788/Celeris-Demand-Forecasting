import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

CUTOFF = pd.Timestamp("2025-10-01")

comparison = pd.read_csv(
    REPORTS / "recursive_vs_frozen_validation.csv"
)
comparison["Date"] = pd.to_datetime(comparison["Date"])

history = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)
history["Date"] = pd.to_datetime(history["Date"])

# Evaluate established pairs only.
comparison = comparison[
    comparison["Pair_Type"] == "ESTABLISHED"
].copy()

historical = history[
    history["Date"] <= CUTOFF
].copy()

pair_stats = (
    historical.groupby(["SKU_ID", "Region"])["Units_Sold"]
    .agg(
        Historical_Mean="mean",
        Historical_Median="median",
        Historical_Zero_Rate=lambda x: (x == 0).mean(),
        Historical_Count="count",
    )
    .reset_index()
)

comparison = comparison.merge(
    pair_stats,
    on=["SKU_ID", "Region"],
    how="left",
    validate="many_to_one",
)

print("Established validation rows:", len(comparison))
print("Pairs:", comparison[["SKU_ID", "Region"]].drop_duplicates().shape[0])
print("Rows without historical stats:", comparison["Historical_Mean"].isna().sum())

actual = comparison["Units_Sold"].to_numpy()

def report(name, predicted):
    error = predicted - actual

    return {
        "Method": name,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": np.abs(error).sum() / np.abs(actual).sum() * 100,
        "Bias": error.sum(),
    }

results = []

for method in ["RECURSIVE", "FROZEN_HISTORY"]:
    subset = comparison[
        comparison["Forecast_Method"] == method
    ].copy()

    error = subset["Forecast"].to_numpy() - subset["Units_Sold"].to_numpy()

    results.append({
        "Method": method,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": np.abs(error).sum() / np.abs(subset["Units_Sold"]).sum() * 100,
        "Bias": error.sum(),
    })

# Historical mean and median baselines.
for col, name in [
    ("Historical_Mean", "HISTORICAL_MEAN"),
    ("Historical_Median", "HISTORICAL_MEDIAN"),
]:
    subset = comparison[
        comparison["Forecast_Method"] == "RECURSIVE"
    ].copy()

    error = subset[col].to_numpy() - subset["Units_Sold"].to_numpy()

    results.append({
        "Method": name,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": np.abs(error).sum() / np.abs(subset["Units_Sold"]).sum() * 100,
        "Bias": error.sum(),
    })

print("\n========== ESTABLISHED-PAIR OVERALL METRICS ==========")
print(pd.DataFrame(results).set_index("Method").round(3).to_string())

# Pair-level MAE comparison.
rows = []

for (sku, region), group in comparison.groupby(["SKU_ID", "Region"]):

    recursive = group[group["Forecast_Method"] == "RECURSIVE"]
    frozen = group[group["Forecast_Method"] == "FROZEN_HISTORY"]

    if recursive.empty or frozen.empty:
        continue

    actual_pair = recursive["Units_Sold"].to_numpy()

    recursive_mae = np.abs(
        recursive["Forecast"].to_numpy() - actual_pair
    ).mean()

    frozen_mae = np.abs(
        frozen["Forecast"].to_numpy() - actual_pair
    ).mean()

    mean_mae = np.abs(
        recursive["Historical_Mean"].to_numpy() - actual_pair
    ).mean()

    median_mae = np.abs(
        recursive["Historical_Median"].to_numpy() - actual_pair
    ).mean()

    rows.append({
        "SKU_ID": sku,
        "Region": region,
        "Recursive_MAE": recursive_mae,
        "Frozen_MAE": frozen_mae,
        "Historical_Mean_MAE": mean_mae,
        "Historical_Median_MAE": median_mae,
    })

pair_results = pd.DataFrame(rows)

print("\n========== PAIR-LEVEL MAE WINS ==========")
for col in [
    "Frozen_MAE",
    "Historical_Mean_MAE",
    "Historical_Median_MAE",
]:
    print(
        col,
        "better than recursive:",
        int((pair_results[col] < pair_results["Recursive_MAE"]).sum()),
    )

print("\nTotal pairs evaluated:", len(pair_results))

# Save diagnostic output.
pair_results.to_csv(
    REPORTS / "established_pair_baseline_comparison.csv",
    index=False,
)

print("\nSaved: reports/established_pair_baseline_comparison.csv")

