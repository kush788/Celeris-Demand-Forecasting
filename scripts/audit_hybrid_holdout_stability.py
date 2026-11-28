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
        Historical_Median="median",
        Zero_Rate=lambda x: (x == 0).mean(),
    )
    .reset_index()
)

df = comparison[
    (comparison["Pair_Type"] == "ESTABLISHED") &
    (comparison["Forecast_Method"] == "RECURSIVE") &
    (comparison["Date"] >= "2026-05-01")
].copy()

df = df.merge(
    stats,
    on=["SKU_ID", "Region"],
    how="left",
    validate="many_to_one",
)

def metrics(actual, predicted):
    error = predicted - actual

    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": np.abs(error).sum() / np.abs(actual).sum() * 100,
        "Bias": error.sum(),
    }

print("========== HOLDOUT THRESHOLD SENSITIVITY ==========")

for threshold in [0.000001, 0.10, 0.20]:

    use_median = df["Zero_Rate"] <= threshold

    prediction = np.where(
        use_median,
        df["Historical_Median"],
        df["Forecast"],
    )

    result = metrics(
        df["Units_Sold"].to_numpy(),
        prediction,
    )

    print(
        f"\nThreshold: {threshold:.2f}",
        "| Pairs routed to median:",
        df.loc[use_median, ["SKU_ID", "Region"]]
        .drop_duplicates().shape[0],
    )

    for key, value in result.items():
        print(f"{key}: {value:.3f}")

print("\n========== MONTH-BY-MONTH HOLDOUT ==========")

df["Hybrid_10"] = np.where(
    df["Zero_Rate"] <= 0.10,
    df["Historical_Median"],
    df["Forecast"],
)

monthly = []

for date, group in df.groupby("Date"):

    actual = group["Units_Sold"].to_numpy()

    recursive_metrics = metrics(
        actual,
        group["Forecast"].to_numpy(),
    )

    hybrid_metrics = metrics(
        actual,
        group["Hybrid_10"].to_numpy(),
    )

    monthly.append({
        "Date": date.strftime("%Y-%m"),
        "Recursive_MAE": recursive_metrics["MAE"],
        "Hybrid_MAE": hybrid_metrics["MAE"],
        "Recursive_WAPE": recursive_metrics["WAPE_pct"],
        "Hybrid_WAPE": hybrid_metrics["WAPE_pct"],
    })

monthly_df = pd.DataFrame(monthly)

print(monthly_df.round(2).to_string(index=False))

monthly_df.to_csv(
    REPORTS / "hybrid_holdout_monthly_stability.csv",
    index=False,
)

print("\nSaved monthly stability report.")

