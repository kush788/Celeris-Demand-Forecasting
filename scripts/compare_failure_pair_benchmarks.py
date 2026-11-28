import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

CUTOFF = pd.Timestamp("2025-10-01")

PAIRS = [
    ("BSS-036", "India"),
    ("HYD-046", "Latin America"),
]

comparison = pd.read_csv(
    REPORTS / "recursive_vs_frozen_validation.csv"
)
comparison["Date"] = pd.to_datetime(comparison["Date"])

history = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)
history["Date"] = pd.to_datetime(history["Date"])

def metrics(actual, predicted):
    error = predicted - actual

    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.abs(error).sum() / np.abs(actual).sum() * 100
            if np.abs(actual).sum() else np.nan
        ),
        "Bias": error.mean(),
    }

for sku, region in PAIRS:

    print("\n" + "=" * 90)
    print(f"{sku} | {region}")
    print("=" * 90)

    actual_rows = comparison[
        (comparison["SKU_ID"] == sku) &
        (comparison["Region"] == region)
    ]

    actual = (
        actual_rows[actual_rows["Forecast_Method"] == "RECURSIVE"]
        .sort_values("Date")["Units_Sold"]
        .reset_index(drop=True)
    )

    historical = history[
        (history["SKU_ID"] == sku) &
        (history["Region"] == region) &
        (history["Date"] <= CUTOFF)
    ]["Units_Sold"]

    historical_mean = historical.mean()
    historical_median = historical.median()

    print("Historical observations:", len(historical))
    print("Historical mean:", historical_mean)
    print("Historical median:", historical_median)

    results = []

    for method in ["RECURSIVE", "FROZEN_HISTORY"]:

        rows = (
            actual_rows[
                actual_rows["Forecast_Method"] == method
            ]
            .sort_values("Date")
        )

        result = metrics(
            actual.to_numpy(),
            rows["Forecast"].to_numpy()
        )

        result["Method"] = method
        results.append(result)

    for name, value in [
        ("HISTORICAL_MEAN", historical_mean),
        ("HISTORICAL_MEDIAN", historical_median),
    ]:
        result = metrics(
            actual.to_numpy(),
            np.full(len(actual), value)
        )
        result["Method"] = name
        results.append(result)

    result_df = pd.DataFrame(results).set_index("Method")
    print("\nVALIDATION METRICS")
    print(result_df.round(3).to_string())

