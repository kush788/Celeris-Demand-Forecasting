import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

CUTOFF = pd.Timestamp("2025-10-01")
THRESHOLDS = [0.000001, 0.10, 0.20]

comparison = pd.read_csv(
    REPORTS / "recursive_vs_frozen_validation.csv"
)
comparison["Date"] = pd.to_datetime(comparison["Date"])

history = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)
history["Date"] = pd.to_datetime(history["Date"])

history = history[history["Date"] <= CUTOFF]

stats = (
    history.groupby(["SKU_ID", "Region"])["Units_Sold"]
    .agg(
        Historical_Median="median",
        Zero_Rate=lambda x: (x == 0).mean(),
    )
    .reset_index()
)

df = comparison[
    (comparison["Pair_Type"] == "ESTABLISHED") &
    (comparison["Forecast_Method"] == "RECURSIVE")
].copy()

df = df.merge(
    stats,
    on=["SKU_ID", "Region"],
    how="left",
    validate="many_to_one",
)

development = df[
    df["Date"].between("2025-11-01", "2026-04-01")
].copy()

holdout = df[
    df["Date"].between("2026-05-01", "2026-10-01")
].copy()


def calculate_metrics(actual, predicted):
    error = predicted - actual

    return {
        "Rows": len(actual),
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.abs(error).sum() / np.abs(actual).sum() * 100
        ),
        "Bias": error.sum(),
    }


def evaluate_threshold(data, threshold):
    use_median = data["Zero_Rate"].to_numpy() <= threshold

    prediction = np.where(
        use_median,
        data["Historical_Median"].to_numpy(),
        data["Forecast"].to_numpy(),
    )

    return calculate_metrics(
        data["Units_Sold"].to_numpy(),
        prediction,
    )


print("Development rows:", len(development))
print("Holdout rows:", len(holdout))

# Select threshold using development period only.
development_results = []

for threshold in THRESHOLDS:
    result = evaluate_threshold(development, threshold)
    result["Threshold"] = threshold
    development_results.append(result)

development_results = pd.DataFrame(development_results)

print("\n========== DEVELOPMENT RESULTS ==========")
print(development_results.round(3).to_string(index=False))

best_row = development_results.loc[
    development_results["MAE"].idxmin()
]
selected_threshold = float(best_row["Threshold"])

print("\nSelected threshold:", selected_threshold)

# Evaluate selected threshold on untouched holdout.
holdout_recursive = calculate_metrics(
    holdout["Units_Sold"].to_numpy(),
    holdout["Forecast"].to_numpy(),
)

holdout_median = calculate_metrics(
    holdout["Units_Sold"].to_numpy(),
    holdout["Historical_Median"].to_numpy(),
)

holdout_hybrid = evaluate_threshold(
    holdout,
    selected_threshold,
)

holdout_results = pd.DataFrame([
    {"Method": "RECURSIVE", **holdout_recursive},
    {"Method": "HISTORICAL_MEDIAN_ALL", **holdout_median},
    {
        "Method": f"HYBRID_THRESHOLD_{selected_threshold:.2f}",
        **holdout_hybrid,
    },
]).set_index("Method")

print("\n========== UNTOUCHED HOLDOUT RESULTS ==========")
print(holdout_results.round(3).to_string())

# Pair-level holdout comparison.
pair_rows = []

for (sku, region), group in holdout.groupby(["SKU_ID", "Region"]):

    actual = group["Units_Sold"].to_numpy()
    recursive = group["Forecast"].to_numpy()
    median = group["Historical_Median"].to_numpy()

    use_median = group["Zero_Rate"].iloc[0] <= selected_threshold
    hybrid = median if use_median else recursive

    pair_rows.append({
        "SKU_ID": sku,
        "Region": region,
        "Zero_Rate": group["Zero_Rate"].iloc[0],
        "Recursive_MAE": np.abs(recursive - actual).mean(),
        "Hybrid_MAE": np.abs(hybrid - actual).mean(),
        "Routed_To_Median": use_median,
    })

pair_results = pd.DataFrame(pair_rows)

wins = (
    pair_results["Hybrid_MAE"] <
    pair_results["Recursive_MAE"]
).sum()

losses = (
    pair_results["Hybrid_MAE"] >
    pair_results["Recursive_MAE"]
).sum()

ties = (
    pair_results["Hybrid_MAE"] ==
    pair_results["Recursive_MAE"]
).sum()

print("\n========== HOLDOUT PAIR-LEVEL RESULTS ==========")
print("Pairs:", len(pair_results))
print("Hybrid wins:", int(wins))
print("Hybrid losses:", int(losses))
print("Ties:", int(ties))
print("Pairs routed to median:", int(pair_results["Routed_To_Median"].sum()))

# Save results.
development_results.to_csv(
    REPORTS / "hybrid_threshold_development.csv",
    index=False,
)

holdout_results.to_csv(
    REPORTS / "hybrid_threshold_temporal_holdout.csv",
)

pair_results.to_csv(
    REPORTS / "hybrid_threshold_holdout_pairs.csv",
    index=False,
)

print("\nSaved temporal holdout reports.")

