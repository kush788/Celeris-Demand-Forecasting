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

history = history[history["Date"] <= CUTOFF]

stats = (
    history.groupby(["SKU_ID", "Region"])["Units_Sold"]
    .agg(
        Historical_Mean="mean",
        Historical_Median="median",
        Zero_Rate=lambda x: (x == 0).mean(),
    )
    .reset_index()
)

df = comparison.merge(
    stats,
    on=["SKU_ID", "Region"],
    how="inner",
    validate="many_to_one",
)

df = df[df["Pair_Type"] == "ESTABLISHED"].copy()

df["Demand_Regime"] = pd.cut(
    df["Zero_Rate"],
    bins=[-0.000001, 0, 0.20, 0.50, 1.000001],
    labels=[
        "ZERO_RATE_0",
        "ZERO_RATE_0_TO_20",
        "ZERO_RATE_20_TO_50",
        "ZERO_RATE_ABOVE_50",
    ],
)

# Keep the two XGBoost variants and calculate metrics
# for the two historical baselines on recursive rows.
rows = []

for regime, group in df.groupby("Demand_Regime", observed=True):

    recursive = group[
        group["Forecast_Method"] == "RECURSIVE"
    ].copy()

    frozen = group[
        group["Forecast_Method"] == "FROZEN_HISTORY"
    ].copy()

    actual = recursive["Units_Sold"].to_numpy()

    methods = {
        "RECURSIVE": recursive["Forecast"].to_numpy(),
        "FROZEN_HISTORY": frozen["Forecast"].to_numpy(),
        "HISTORICAL_MEAN": recursive["Historical_Mean"].to_numpy(),
        "HISTORICAL_MEDIAN": recursive["Historical_Median"].to_numpy(),
    }

    print("\n" + "=" * 95)
    print("DEMAND REGIME:", regime)
    print("Validation rows:", len(recursive))
    print("Unique pairs:", recursive[["SKU_ID", "Region"]].drop_duplicates().shape[0])

    for name, predicted in methods.items():

        error = predicted - actual

        rows.append({
            "Demand_Regime": str(regime),
            "Method": name,
            "Rows": len(actual),
            "MAE": np.abs(error).mean(),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "WAPE_pct": np.abs(error).sum() / np.abs(actual).sum() * 100,
            "Bias": error.sum(),
        })

    # Pair-level MAE wins against recursive.
    pair_wins = {
        "FROZEN_HISTORY": 0,
        "HISTORICAL_MEAN": 0,
        "HISTORICAL_MEDIAN": 0,
    }

    pair_count = 0

    for (sku, region), pair in group.groupby(["SKU_ID", "Region"]):

        rec = pair[pair["Forecast_Method"] == "RECURSIVE"]
        fro = pair[pair["Forecast_Method"] == "FROZEN_HISTORY"]

        if rec.empty or fro.empty:
            continue

        y = rec["Units_Sold"].to_numpy()
        rec_mae = np.abs(rec["Forecast"].to_numpy() - y).mean()

        alternatives = {
            "FROZEN_HISTORY": np.abs(fro["Forecast"].to_numpy() - y).mean(),
            "HISTORICAL_MEAN": np.abs(rec["Historical_Mean"].to_numpy() - y).mean(),
            "HISTORICAL_MEDIAN": np.abs(rec["Historical_Median"].to_numpy() - y).mean(),
        }

        pair_count += 1

        for method, mae in alternatives.items():
            if mae < rec_mae:
                pair_wins[method] += 1

    print("\nPAIR-LEVEL WINS AGAINST RECURSIVE")
    print("Pairs evaluated:", pair_count)

    for method, wins in pair_wins.items():
        print(f"{method}: {wins} ({wins / pair_count * 100:.1f}%)")

print("\n========== METRICS BY DEMAND REGIME ==========")
result = pd.DataFrame(rows)

print(
    result.pivot(
        index="Demand_Regime",
        columns="Method",
        values=["MAE", "RMSE", "WAPE_pct", "Bias"],
    ).round(2).to_string()
)

result.to_csv(
    REPORTS / "demand_regime_baseline_comparison.csv",
    index=False,
)

print("\nSaved: reports/demand_regime_baseline_comparison.csv")

