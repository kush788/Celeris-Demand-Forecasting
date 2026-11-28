
import json
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_FORECASTS,
    REPORTS,
)


# Use all actual training demand through October 2026.
CUTOFF = pd.Timestamp("2026-10-01")

KEYS = ["SKU_ID", "Region"]
GRAIN_KEYS = ["Date", "SKU_ID", "Region"]

TRAIN_FILE = DATA_PROCESSED / "train_demand_features.parquet"
TEST_FILE = DATA_PROCESSED / "test_modeling_base.parquet"

COLD_START_FILE = (
    DATA_FORECASTS / "planned_cold_start_forecasts.csv"
)

OUTPUT_FILE = (
    DATA_FORECASTS / "established_seasonal_naive_forecasts.csv"
)

METRICS_FILE = (
    REPORTS / "established_seasonal_naive_forecast_report.json"
)


def main():
    print("\n========== ESTABLISHED SEASONAL NAIVE FORECAST ==========")

    # ---------------------------------------------------------
    # 1. Load training history
    # ---------------------------------------------------------
    training = pd.read_parquet(TRAIN_FILE)
    training["Date"] = pd.to_datetime(training["Date"])

    historical = training.loc[
        training["Date"] <= CUTOFF,
        ["Date", "SKU_ID", "Region", "Units_Sold"],
    ].copy()

    if historical["Units_Sold"].isna().any():
        raise ValueError(
            "Training history contains missing Units_Sold values."
        )

    # Build actual demand history for each SKU-region pair.
    history_by_pair = {}

    for (sku, region), group in historical.groupby(KEYS, sort=False):
        history_by_pair[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples(index=False)
        }

    print("Historical rows:", len(historical))
    print("Historical SKU-region pairs:", len(history_by_pair))
    print("Historical cutoff:", CUTOFF.date())

    # ---------------------------------------------------------
    # 2. Load test keys and planned cold-start forecasts
    # ---------------------------------------------------------
    test = pd.read_parquet(TEST_FILE)
    test["Date"] = pd.to_datetime(test["Date"])

    cold = pd.read_csv(COLD_START_FILE)
    cold["Date"] = pd.to_datetime(cold["Date"])

    required_cold_columns = GRAIN_KEYS + ["Units_Sold_Forecast"]

    missing_columns = set(required_cold_columns) - set(cold.columns)

    if missing_columns:
        raise ValueError(
            f"Cold-start file is missing columns: {sorted(missing_columns)}"
        )

    # Validate test and cold-start grain.
    if test.duplicated(GRAIN_KEYS).any():
        raise ValueError("Duplicate Date-SKU-Region keys in test data.")

    if cold.duplicated(GRAIN_KEYS).any():
        raise ValueError("Duplicate Date-SKU-Region keys in cold-start forecasts.")

    test_keys = set(
        test[GRAIN_KEYS].itertuples(index=False, name=None)
    )

    cold_keys = set(
        cold[GRAIN_KEYS].itertuples(index=False, name=None)
    )

    if not cold_keys.issubset(test_keys):
        raise ValueError(
            "Cold-start forecasts contain keys not present in test data."
        )

    cold_pairs = set(
        cold[KEYS].itertuples(index=False, name=None)
    )

    # Separate established and cold-start test rows by pair.
    established = test[
        ~test.set_index(KEYS).index.isin(
            pd.MultiIndex.from_tuples(cold_pairs, names=KEYS)
        )
    ].copy()

    print("\nTest rows:", len(test))
    print("Cold-start forecast rows:", len(cold))
    print("Cold-start SKU-region pairs:", len(cold_pairs))
    print("Established test rows:", len(established))

    if len(cold) != 117:
        raise ValueError(
            f"Expected 117 cold-start forecasts, found {len(cold)}."
        )

    if len(established) + len(cold) != len(test):
        raise ValueError("Test rows are not fully partitioned.")

    # Every established pair must have historical demand.
    established_pairs = set(
        established[KEYS].itertuples(index=False, name=None)
    )

    missing_history_pairs = established_pairs - set(history_by_pair)

    if missing_history_pairs:
        raise ValueError(
            "Established pairs without training history: "
            f"{list(missing_history_pairs)[:10]}"
        )

    print("Established SKU-region pairs:", len(established_pairs))

    # ---------------------------------------------------------
    # 3. Recursive seasonal-naive forecasting
    # ---------------------------------------------------------
    established = established.sort_values(
        ["Date", "SKU_ID", "Region"]
    ).reset_index(drop=True)

    results = []

    # Process one month at a time, from earliest to latest.
    for month in sorted(established["Date"].unique()):
        month = pd.Timestamp(month)

        month_rows = established[
            established["Date"] == month
        ]

        for row in month_rows.itertuples(index=False):
            key = (row.SKU_ID, row.Region)
            history = history_by_pair[key]

            # Same month one year earlier.
            seasonal_date = month - pd.DateOffset(months=12)

            if seasonal_date in history:
                raw_forecast = history[seasonal_date]
                method = "SAME_MONTH_LAST_YEAR"

            elif history:
                latest_date = max(history)
                raw_forecast = history[latest_date]
                method = "LATEST_AVAILABLE"

            else:
                raise ValueError(
                    f"No historical demand for {key} at {month}."
                )

            if not np.isfinite(raw_forecast):
                raise ValueError(
                    f"Non-finite forecast for {key} at {month}."
                )

            # Preserve the backtest's non-negative clipping rule.
            forecast = max(0.0, float(raw_forecast))

            results.append({
                "Date": month,
                "SKU_ID": row.SKU_ID,
                "Region": row.Region,
                "Raw_Forecast": float(raw_forecast),
                "Units_Sold_Forecast": forecast,
                "Forecast_Method": method,
            })

            # Append the prediction, not an actual test value.
            history[month] = forecast

    result_df = pd.DataFrame(results)

    # ---------------------------------------------------------
    # 4. Validate forecast output
    # ---------------------------------------------------------
    if result_df.empty:
        raise ValueError("No established forecasts were generated.")

    if result_df.duplicated(GRAIN_KEYS).any():
        raise ValueError("Duplicate keys in established forecasts.")

    result_keys = set(
        result_df[GRAIN_KEYS].itertuples(index=False, name=None)
    )

    established_keys = set(
        established[GRAIN_KEYS].itertuples(index=False, name=None)
    )

    if result_keys != established_keys:
        missing = established_keys - result_keys
        extra = result_keys - established_keys

        raise ValueError(
            f"Forecast key mismatch. Missing: {len(missing)}, "
            f"Extra: {len(extra)}"
        )

    if result_df["Units_Sold_Forecast"].isna().any():
        raise ValueError("Missing established forecasts.")

    if (result_df["Units_Sold_Forecast"] < 0).any():
        raise ValueError("Negative established forecasts found.")

    # ---------------------------------------------------------
    # 5. Save forecasts and report
    # ---------------------------------------------------------
    result_df = result_df.sort_values(
        GRAIN_KEYS
    ).reset_index(drop=True)

    result_df.to_csv(OUTPUT_FILE, index=False)

    report = {
        "training_cutoff": str(CUTOFF.date()),
        "test_start": str(test["Date"].min().date()),
        "test_end": str(test["Date"].max().date()),
        "test_rows": int(len(test)),
        "cold_start_rows": int(len(cold)),
        "established_rows": int(len(result_df)),
        "established_pairs": int(len(established_pairs)),
        "recursive_forecasting": True,
        "forecast_rule": (
            "Same month previous year; if unavailable, "
            "latest available historical or predicted value. "
            "Predictions are recursively appended to history."
        ),
        "forecast_method_counts": {
            str(method): int(count)
            for method, count in (
                result_df["Forecast_Method"].value_counts().items()
            )
        },
        "forecast_summary": {
            "minimum": float(result_df["Units_Sold_Forecast"].min()),
            "mean": float(result_df["Units_Sold_Forecast"].mean()),
            "maximum": float(result_df["Units_Sold_Forecast"].max()),
        },
        "validation": {
            "unique_forecast_keys": int(len(result_keys)),
            "expected_established_keys": int(len(established_keys)),
            "all_keys_match": result_keys == established_keys,
            "missing_forecasts": int(
                result_df["Units_Sold_Forecast"].isna().sum()
            ),
            "negative_forecasts": int(
                (result_df["Units_Sold_Forecast"] < 0).sum()
            ),
        },
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # ---------------------------------------------------------
    # 6. Print summary
    # ---------------------------------------------------------
    print("\n========== FORECAST SUMMARY ==========")
    print("Forecast rows:", len(result_df))
    print("Unique SKU-region pairs:", result_df[KEYS].drop_duplicates().shape[0])

    print("\nForecast method counts:")
    print(result_df["Forecast_Method"].value_counts().to_string())

    print("\nForecast value summary:")
    print(result_df["Units_Sold_Forecast"].describe().to_string())

    print("\nValidation:")
    print(json.dumps(report["validation"], indent=4))

    print("\nSaved forecasts:", OUTPUT_FILE)
    print("Saved report:", METRICS_FILE)

    print("\nEstablished seasonal-naive forecasting completed.")


if __name__ == "__main__":
    main()
