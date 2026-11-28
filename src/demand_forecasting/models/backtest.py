
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.train_global_model import (
    prepare_features,
)

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    MODELS,
    REPORTS,
)


CUTOFF_DATE = pd.Timestamp("2025-10-01")
VALIDATION_START = pd.Timestamp("2025-11-01")
VALIDATION_END = pd.Timestamp("2026-10-01")

TARGET = "Units_Sold"
KEYS = ["SKU_ID", "Region"]

LAGS = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "rows": 0,
            "MAE": None,
            "RMSE": None,
            "WAPE_pct": None,
            "Bias": None,
            "Bias_pct": None,
        }

    error = predicted - actual

    denominator = np.abs(actual).sum()

    bias = error.sum()

    return {
        "rows": int(len(actual)),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "WAPE_pct": float(
            np.abs(error).sum() / denominator * 100
        ) if denominator else None,
        "Bias": float(bias),
        "Bias_pct": float(
            bias / denominator * 100
        ) if denominator else None,
    }


def get_demand_features(history, date, global_start):

    features = {}

    # Exact calendar-month lags.
    for lag in LAGS:

        lag_date = date - pd.DateOffset(months=lag)

        value = history.get(lag_date, np.nan)

        features[f"demand_lag_{lag}"] = value

    # Rolling statistics over previous calendar months.
    for window in ROLLING_WINDOWS:

        values = []

        for offset in range(1, window + 1):

            previous_date = (
                date - pd.DateOffset(months=offset)
            )

            value = history.get(previous_date, np.nan)

            values.append(value)

        valid_values = [
            value
            for value in values
            if pd.notna(value)
        ]

        features[f"demand_rolling_mean_{window}"] = (
            float(np.mean(valid_values))
            if valid_values else np.nan
        )

        features[f"demand_rolling_std_{window}"] = (
            float(np.std(valid_values, ddof=1))
            if len(valid_values) >= 2 else np.nan
        )

        features[f"demand_rolling_count_{window}"] = (
            float(len(valid_values))
        )

    # All historical observations before current month.
    historical_values = [
        value
        for historical_date, value in history.items()
        if historical_date < date and pd.notna(value)
    ]

    features["demand_history_count"] = float(
        len(historical_values)
    )

    features["demand_history_mean"] = (
        float(np.mean(historical_values))
        if historical_values else np.nan
    )

    features["demand_lag_1_missing"] = int(
        pd.isna(features["demand_lag_1"])
    )

    features["demand_lag_12_missing"] = int(
        pd.isna(features["demand_lag_12"])
    )

    features["month_sin"] = np.sin(
        2 * np.pi * date.month / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * date.month / 12
    )

    features["year_index"] = (
        date.year - global_start.year
    )

    return features


def main():

    print("\n========== RECURSIVE XGBOOST BACKTEST ==========")

    train_path = (
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    df = pd.read_parquet(train_path)

    df["Date"] = pd.to_datetime(df["Date"])

    # Separate historical data and validation data.
    historical = df[
        df["Date"] <= CUTOFF_DATE
    ].copy()

    validation = df[
        df["Date"].between(
            VALIDATION_START,
            VALIDATION_END,
        )
    ].copy()

    if validation.empty:
        raise ValueError("Validation dataset is empty.")

    if validation[TARGET].isna().any():
        raise ValueError(
            "Validation targets contain missing values."
        )

    print("Historical rows:", len(historical))
    print("Validation rows:", len(validation))

    print(
        "Validation period:",
        validation["Date"].min(),
        "to",
        validation["Date"].max(),
    )

    # Load saved model.
    model_path = MODELS / "global_xgb_backtest.json"

    model = xgb.XGBRegressor()

    model.load_model(str(model_path))

    # Load saved feature/category metadata.
    metadata_path = (
        REPORTS / "global_xgb_backtest_metadata.json"
    )

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    # Initialize history with actual sales through cutoff.
    # Validation actuals are deliberately excluded.
    history_by_pair = {}

    for (sku, region), group in historical.groupby(
        KEYS,
        sort=False,
    ):

        history_by_pair[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples()
        }

    train_pairs = set(history_by_pair.keys())

    global_start = historical["Date"].min()

    validation_months = sorted(
        validation["Date"].unique()
    )

    prediction_frames = []

    print("\nStarting month-by-month recursive forecasting...")

    for month in validation_months:

        month = pd.Timestamp(month)

        month_rows = validation[
            validation["Date"] == month
        ].copy()

        dynamic_features = []

        for row in month_rows.itertuples():

            pair = (row.SKU_ID, row.Region)

            history = history_by_pair.get(pair, {})

            dynamic_features.append(
                get_demand_features(
                    history,
                    month,
                    global_start,
                )
            )

        dynamic_df = pd.DataFrame(
            dynamic_features,
            index=month_rows.index,
        )

        # Replace precomputed demand features with
        # recursively constructed features.
        demand_columns = [
            column
            for column in dynamic_df.columns
            if column.startswith("demand_")
            or column in [
                "month_sin",
                "month_cos",
                "year_index",
            ]
        ]

        for column in demand_columns:
            month_rows[column] = dynamic_df[column]

        # Prepare model input using saved training categories.
        X_month, _, _ = prepare_features(
            month_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        raw_predictions = model.predict(X_month)

        # Operational forecasts cannot be negative.
        clipped_predictions = np.maximum(
            raw_predictions,
            0,
        )

        month_rows["Forecast_Raw"] = raw_predictions

        month_rows["Forecast"] = clipped_predictions

        month_rows["Pair_Type"] = [
            "ESTABLISHED" if (sku, region) in train_pairs
            else "COLD_START"
            for sku, region in zip(
                month_rows["SKU_ID"],
                month_rows["Region"],
            )
        ]

        prediction_frames.append(
            month_rows[
                [
                    "Date",
                    "SKU_ID",
                    "Region",
                    TARGET,
                    "Forecast_Raw",
                    "Forecast",
                    "Pair_Type",
                ]
            ].copy()
        )

        # Append predictions, NEVER actual validation sales.
        for row, prediction in zip(
            month_rows.itertuples(),
            clipped_predictions,
        ):

            pair = (row.SKU_ID, row.Region)

            if pair not in history_by_pair:
                history_by_pair[pair] = {}

            history_by_pair[pair][month] = float(
                prediction
            )

        print(
            month.strftime("%Y-%m"),
            "| rows:",
            len(month_rows),
            "| predictions:",
            len(clipped_predictions),
        )

    # Combine all monthly predictions.
    results = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    results = results.sort_values(
        ["Date", "SKU_ID", "Region"]
    ).reset_index(drop=True)

    if results.duplicated(
        ["Date", "SKU_ID", "Region"]
    ).any():
        raise ValueError(
            "Duplicate keys in backtest predictions."
        )

    # Overall metrics.
    overall = calculate_metrics(
        results[TARGET],
        results["Forecast"],
    )

    overall_raw = calculate_metrics(
        results[TARGET],
        results["Forecast_Raw"],
    )

    # Established and cold-start evaluation separately.
    segment_metrics = {}

    for segment in ["ESTABLISHED", "COLD_START"]:

        subset = results[
            results["Pair_Type"] == segment
        ]

        segment_metrics[segment] = calculate_metrics(
            subset[TARGET],
            subset["Forecast"],
        )

    # Per-SKU evaluation.
    sku_metrics = {}

    for sku, group in results.groupby("SKU_ID"):

        sku_metrics[sku] = calculate_metrics(
            group[TARGET],
            group["Forecast"],
        )

    # Save prediction results.
    prediction_path = (
        REPORTS / "global_xgb_recursive_backtest.csv"
    )

    results.to_csv(
        prediction_path,
        index=False,
    )

    report = {
        "training_cutoff": str(CUTOFF_DATE.date()),
        "validation_start": str(VALIDATION_START.date()),
        "validation_end": str(VALIDATION_END.date()),
        "recursive_forecasting": True,
        "validation_rows": len(results),
        "overall_clipped": overall,
        "overall_raw": overall_raw,
        "segment_metrics": segment_metrics,
        "sku_metrics": sku_metrics,
    }

    metrics_path = (
        REPORTS / "global_xgb_recursive_backtest_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n========== BACKTEST RESULTS ==========")

    print("\nOverall clipped forecasts:")
    print(json.dumps(overall, indent=4))

    print("\nOverall raw forecasts:")
    print(json.dumps(overall_raw, indent=4))

    print("\nSegment metrics:")

    for segment, metrics in segment_metrics.items():

        print("\n", segment)

        print(json.dumps(metrics, indent=4))

    print("\nPer-SKU metrics:")

    for sku, metrics in sku_metrics.items():

        print("\n", sku)

        print(json.dumps(metrics, indent=4))

    print("\nSaved predictions:", prediction_path)
    print("Saved metrics:", metrics_path)

    print("\nRecursive backtest completed.")


if __name__ == "__main__":
    main()
