
import json
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import REPORTS


XGB_FILE = REPORTS / "global_xgb_recursive_backtest.csv"
SEASONAL_FILE = REPORTS / "seasonal_naive_backtest.csv"
COLD_START_FILE = REPORTS / "cold_start_validation_predictions.csv"

OUTPUT_FILE = REPORTS / "hybrid_backtest_predictions.csv"
METRICS_FILE = REPORTS / "hybrid_backtest_metrics.json"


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
    print("\n========== HYBRID BACKTEST EVALUATION ==========")

    xgb = pd.read_csv(XGB_FILE)
    seasonal = pd.read_csv(SEASONAL_FILE)
    cold = pd.read_csv(COLD_START_FILE)

    for df in [xgb, seasonal, cold]:
        df["Date"] = pd.to_datetime(df["Date"])

    keys = ["Date", "SKU_ID", "Region"]

    # Validate that the XGBoost file contains the complete validation set.
    if xgb.duplicated(keys).any():
        raise ValueError("Duplicate keys found in XGBoost predictions.")

    if seasonal.duplicated(keys).any():
        raise ValueError("Duplicate keys found in seasonal predictions.")

    if cold.duplicated(keys).any():
        raise ValueError("Duplicate keys found in cold-start predictions.")

    established = xgb[
        xgb["Pair_Type"] == "ESTABLISHED"
    ][keys + ["Units_Sold"]].merge(
        seasonal[keys + ["Forecast"]],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (established["_merge"] == "both").all():
        raise ValueError("Some established rows have no seasonal forecast.")

    established = established.drop(columns="_merge")
    established["Forecast_Hybrid"] = established["Forecast"]
    established["Forecast_Method"] = "SEASONAL_NAIVE"

    # Use the independently evaluated cohort predictions for cold-start rows.
    cold_result = cold[
        keys + ["Units_Sold", "Units_Sold_Forecast", "Selected_Cohort"]
    ].copy()

    cold_result = cold_result.rename(
        columns={
            "Units_Sold_Forecast": "Forecast_Hybrid",
            "Selected_Cohort": "Forecast_Method",
        }
    )

    cold_result["Forecast_Method"] = (
        "COLD_START_" + cold_result["Forecast_Method"].astype(str)
    )

    # Verify actual values match the original XGBoost validation file.
    xgb_cold = xgb[
        xgb["Pair_Type"] == "COLD_START"
    ][keys + ["Units_Sold"]]

    check = cold_result.merge(
        xgb_cold,
        on=keys,
        how="outer",
        suffixes=("_cohort", "_validation"),
        indicator=True,
        validate="one_to_one",
    )

    if not (check["_merge"] == "both").all():
        raise ValueError("Cold-start keys do not match validation keys.")

    if not np.allclose(
        check["Units_Sold_cohort"],
        check["Units_Sold_validation"],
    ):
        raise ValueError("Cold-start actuals do not match validation actuals.")

    cold_result = cold_result[
        keys + ["Units_Sold", "Forecast_Hybrid", "Forecast_Method"]
    ]

    # Combine established and cold-start predictions.
    hybrid = pd.concat(
        [established, cold_result],
        ignore_index=True,
    )

    hybrid = hybrid.sort_values(keys).reset_index(drop=True)

    # Validate row count and key uniqueness.
    if len(hybrid) != len(xgb):
        raise ValueError(
            f"Expected {len(xgb)} rows, got {len(hybrid)}."
        )

    if hybrid.duplicated(keys).any():
        raise ValueError("Duplicate keys found in hybrid predictions.")

    if hybrid["Forecast_Hybrid"].isna().any():
        raise ValueError("Hybrid forecast contains missing values.")

    # Compare actual values against the original validation file.
    original = xgb[keys + ["Units_Sold"]]

    comparison = hybrid.merge(
        original,
        on=keys,
        how="outer",
        suffixes=("_hybrid", "_original"),
        indicator=True,
        validate="one_to_one",
    )

    if not (comparison["_merge"] == "both").all():
        raise ValueError("Hybrid keys do not match original validation keys.")

    if not np.allclose(
        comparison["Units_Sold_hybrid"],
        comparison["Units_Sold_original"],
    ):
        raise ValueError("Hybrid actuals do not match original actuals.")

    # Calculate segment and overall metrics.
    metrics = {
        "validation_rows": int(len(hybrid)),
        "established_rows": int(len(established)),
        "cold_start_rows": int(len(cold_result)),
        "overall": calculate_metrics(
            hybrid["Units_Sold"],
            hybrid["Forecast_Hybrid"],
        ),
        "segments": {},
    }

    metrics["segments"]["ESTABLISHED"] = calculate_metrics(
        established["Units_Sold"],
        established["Forecast_Hybrid"],
    )

    metrics["segments"]["COLD_START"] = calculate_metrics(
        cold_result["Units_Sold"],
        cold_result["Forecast_Hybrid"],
    )

    metrics["forecast_method_counts"] = {
        str(key): int(value)
        for key, value in hybrid["Forecast_Method"].value_counts().items()
    }

    hybrid.to_csv(OUTPUT_FILE, index=False)

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== HYBRID METRICS ==========")
    print(json.dumps(metrics, indent=4))

    print("\nSaved predictions:", OUTPUT_FILE)
    print("Saved metrics:", METRICS_FILE)
    print("\nHybrid evaluation completed successfully.")


if __name__ == "__main__":
    main()
