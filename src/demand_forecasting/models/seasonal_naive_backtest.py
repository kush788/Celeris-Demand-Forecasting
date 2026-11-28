
import json
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_FEATURES,
    REPORTS,
)


CUTOFF = pd.Timestamp("2025-10-01")
KEYS = ["SKU_ID", "Region"]

PREDICTION_FILE = REPORTS / "global_xgb_recursive_backtest.csv"
from demand_forecasting.utils.paths import DATA_PROCESSED

TRAIN_FILE = DATA_PROCESSED / "train_demand_features.parquet"

OUTPUT_FILE = REPORTS / "seasonal_naive_backtest.csv"
METRICS_FILE = REPORTS / "seasonal_naive_backtest_metrics.json"


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    errors = predicted - actual
    denominator = np.abs(actual).sum()

    return {
        "rows": int(len(actual)),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "WAPE_pct": (
            float(np.abs(errors).sum() / denominator * 100)
            if denominator > 0 else None
        ),
        "Bias": float(errors.sum()),
        "Bias_pct": (
            float(errors.sum() / denominator * 100)
            if denominator > 0 else None
        ),
    }


def main():
    print("\n========== SEASONAL NAIVE BACKTEST ==========")

    predictions = pd.read_csv(PREDICTION_FILE)
    predictions["Date"] = pd.to_datetime(predictions["Date"])

    # Only established pairs have historical demand for this baseline.
    validation = predictions[
        predictions["Pair_Type"] == "ESTABLISHED"
    ].copy()

    validation = validation.sort_values(
        ["Date", "SKU_ID", "Region"]
    ).reset_index(drop=True)

    training = pd.read_parquet(TRAIN_FILE)
    training["Date"] = pd.to_datetime(training["Date"])

    historical = training[
        training["Date"] <= CUTOFF
    ][["Date", "SKU_ID", "Region", "Units_Sold"]].copy()

    # Actual historical demand is used only up to the cutoff.
    history_by_pair = {}

    for (sku, region), group in historical.groupby(KEYS, sort=False):
        history_by_pair[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples(index=False)
        }

    print("Established validation rows:", len(validation))
    print("Historical pairs:", len(history_by_pair))

    results = []

    # Process one month at a time.
    for month in sorted(validation["Date"].unique()):
        month = pd.Timestamp(month)

        month_rows = validation[
            validation["Date"] == month
        ]

        for row in month_rows.itertuples(index=False):
            key = (row.SKU_ID, row.Region)
            history = history_by_pair.get(key, {})

            # Seasonal naive: same month one year earlier.
            seasonal_date = month - pd.DateOffset(months=12)

            if seasonal_date in history:
                raw_forecast = history[seasonal_date]
                method = "SAME_MONTH_LAST_YEAR"

            elif history:
                # Fallback when the exact seasonal month is unavailable.
                latest_date = max(history)
                raw_forecast = history[latest_date]
                method = "LATEST_AVAILABLE"

            else:
                # An established validation pair should have history.
                raise ValueError(
                    f"No historical demand found for {key} at {month}"
                )

            forecast = max(0.0, float(raw_forecast))

            results.append({
                "Date": month,
                "SKU_ID": row.SKU_ID,
                "Region": row.Region,
                "Units_Sold": float(row.Units_Sold),
                "Forecast": forecast,
                "Baseline_Method": method,
            })

            # Recursive evaluation: append prediction, never validation actual.
            history[month] = forecast
            history_by_pair[key] = history

    result_df = pd.DataFrame(results)

    result_df.to_csv(OUTPUT_FILE, index=False)

    metrics = {
        "training_cutoff": str(CUTOFF.date()),
        "validation_start": str(result_df["Date"].min().date()),
        "validation_end": str(result_df["Date"].max().date()),
        "recursive_forecasting": True,
        "forecast_rule": (
            "Same month previous year; if unavailable, "
            "latest available historical or predicted value"
        ),
        "overall": calculate_metrics(
            result_df["Units_Sold"],
            result_df["Forecast"],
        ),
        "baseline_method_counts": {
            str(key): int(value)
            for key, value in result_df[
                "Baseline_Method"
            ].value_counts().items()
        },
    }

    # Per-SKU metrics for diagnostic comparison.
    sku_metrics = {}

    for sku, group in result_df.groupby("SKU_ID"):
        sku_metrics[sku] = calculate_metrics(
            group["Units_Sold"],
            group["Forecast"],
        )

    metrics["sku_metrics"] = sku_metrics

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== BASELINE METRICS ==========")
    print(json.dumps(metrics["overall"], indent=4))

    print("\nBaseline method counts:")
    print(result_df["Baseline_Method"].value_counts().to_string())

    print("\nSaved predictions:", OUTPUT_FILE)
    print("Saved metrics:", METRICS_FILE)
    print("\nSeasonal-naive backtest completed.")


if __name__ == "__main__":
    main()
