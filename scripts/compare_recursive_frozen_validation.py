import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.backtest import (
    CUTOFF_DATE,
    VALIDATION_START,
    VALIDATION_END,
    TARGET,
    KEYS,
    get_demand_features,
    calculate_metrics,
)

from demand_forecasting.models.train_global_model import (
    prepare_features,
)

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    MODELS,
    REPORTS,
)


def main():

    print("\n========== RECURSIVE VS FROZEN VALIDATION ==========")

    df = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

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
        raise ValueError("Validation data is empty.")

    if validation[TARGET].isna().any():
        raise ValueError("Validation targets contain missing values.")

    model = xgb.XGBRegressor()

    model.load_model(
        str(MODELS / "global_xgb_backtest.json")
    )

    with open(
        REPORTS / "global_xgb_backtest_metadata.json",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    # Initialize actual history through the cutoff.
    initial_history = {}

    for (sku, region), group in historical.groupby(
        KEYS,
        sort=False,
    ):

        initial_history[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples()
        }

    train_pairs = set(initial_history)

    global_start = historical["Date"].min()

    recursive_history = {
        pair: values.copy()
        for pair, values in initial_history.items()
    }

    frozen_history = {
        pair: values.copy()
        for pair, values in initial_history.items()
    }

    recursive_frames = []
    frozen_frames = []

    for month in sorted(validation["Date"].unique()):

        month = pd.Timestamp(month)

        month_rows = validation[
            validation["Date"] == month
        ].copy()

        # ------------------------------------------------
        # RECURSIVE: use previous predictions as history.
        # ------------------------------------------------

        recursive_dynamic = []

        for row in month_rows.itertuples():

            pair = (row.SKU_ID, row.Region)

            history = recursive_history.get(pair, {})

            recursive_dynamic.append(
                get_demand_features(
                    history,
                    month,
                    global_start,
                )
            )

        recursive_features = pd.DataFrame(
            recursive_dynamic,
            index=month_rows.index,
        )

        recursive_rows = month_rows.copy()

        # ------------------------------------------------
        # FROZEN: always use actual history through cutoff.
        # ------------------------------------------------

        frozen_dynamic = []

        for row in month_rows.itertuples():

            pair = (row.SKU_ID, row.Region)

            history = frozen_history.get(pair, {})

            frozen_dynamic.append(
                get_demand_features(
                    history,
                    month,
                    global_start,
                )
            )

        frozen_features = pd.DataFrame(
            frozen_dynamic,
            index=month_rows.index,
        )

        # Replace dynamic demand/calendar features.
        frozen_rows = month_rows.copy()

        recursive_rows["Pair_Type"] = [
            "ESTABLISHED" if (sku, region) in train_pairs
            else "COLD_START"
            for sku, region in zip(
                recursive_rows["SKU_ID"],
                recursive_rows["Region"],
            )
        ]

        frozen_rows["Pair_Type"] = [
            "ESTABLISHED" if (sku, region) in train_pairs
            else "COLD_START"
            for sku, region in zip(
                frozen_rows["SKU_ID"],
                frozen_rows["Region"],
            )
        ]

        # Prepare and predict recursive scenario.
        for column in recursive_features.columns:
            recursive_rows[column] = recursive_features[column]

        X_recursive, _, _ = prepare_features(
            recursive_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        recursive_predictions = np.maximum(
            model.predict(X_recursive),
            0,
        )

        # Prepare and predict frozen-history scenario.
        for column in frozen_features.columns:
            frozen_rows[column] = frozen_features[column]

        X_frozen, _, _ = prepare_features(
            frozen_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        frozen_predictions = np.maximum(
            model.predict(X_frozen),
            0,
        )

        # Store both predictions.
        recursive_rows["Forecast"] = recursive_predictions
        recursive_rows["Forecast_Method"] = "RECURSIVE"

        frozen_rows["Forecast"] = frozen_predictions
        frozen_rows["Forecast_Method"] = "FROZEN_HISTORY"

        for output_rows, destination in [
            (recursive_rows, recursive_frames),
            (frozen_rows, frozen_frames),
        ]:

            destination.append(
                output_rows[
                    [
                        "Date",
                        "SKU_ID",
                        "Region",
                        TARGET,
                        "Forecast",
                        "Pair_Type",
                        "Forecast_Method",
                    ]
                ].copy()
            )

        # Only recursive predictions enter recursive history.
        for row, prediction in zip(
            month_rows.itertuples(),
            recursive_predictions,
        ):

            pair = (row.SKU_ID, row.Region)

            if pair not in recursive_history:
                recursive_history[pair] = {}

            recursive_history[pair][month] = float(prediction)

        print(
            month.strftime("%Y-%m"),
            "| rows:", len(month_rows),
            "| recursive:", len(recursive_predictions),
            "| frozen:", len(frozen_predictions),
        )

    recursive_results = pd.concat(
        recursive_frames,
        ignore_index=True,
    )

    frozen_results = pd.concat(
        frozen_frames,
        ignore_index=True,
    )

    results = pd.concat(
        [recursive_results, frozen_results],
        ignore_index=True,
    )

    # Overall comparison.
    summary = {}

    for method, group in results.groupby("Forecast_Method"):

        summary[method] = calculate_metrics(
            group[TARGET],
            group["Forecast"],
        )

    # Established and cold-start comparisons.
    segment_summary = {}

    for segment, group in results.groupby("Pair_Type"):

        segment_summary[segment] = {}

        for method, subset in group.groupby("Forecast_Method"):

            segment_summary[segment][method] = calculate_metrics(
                subset[TARGET],
                subset["Forecast"],
            )

    # Pair-level comparison.
    pair_summary = []

    for (sku, region), group in results.groupby(KEYS):

        row = {
            "SKU_ID": sku,
            "Region": region,
        }

        for method in ["RECURSIVE", "FROZEN_HISTORY"]:

            subset = group[
                group["Forecast_Method"] == method
            ]

            metrics = calculate_metrics(
                subset[TARGET],
                subset["Forecast"],
            )

            for metric in ["MAE", "RMSE", "WAPE_pct", "Bias_pct"]:
                row[f"{method}_{metric}"] = metrics[metric]

        pair_summary.append(row)

    pair_summary = pd.DataFrame(pair_summary)

    results.to_csv(
        REPORTS / "recursive_vs_frozen_validation.csv",
        index=False,
    )

    pair_summary.to_csv(
        REPORTS / "recursive_vs_frozen_pair_metrics.csv",
        index=False,
    )

    report = {
        "training_cutoff": str(CUTOFF_DATE.date()),
        "validation_start": str(VALIDATION_START.date()),
        "validation_end": str(VALIDATION_END.date()),
        "validation_rows": len(validation),
        "overall": summary,
        "segments": segment_summary,
    }

    with open(
        REPORTS / "recursive_vs_frozen_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== OVERALL METRICS ==========")
    print(json.dumps(summary, indent=4))

    print("\n========== SEGMENT METRICS ==========")
    print(json.dumps(segment_summary, indent=4))

    print("\nSaved:")
    print("recursive_vs_frozen_validation.csv")
    print("recursive_vs_frozen_pair_metrics.csv")
    print("recursive_vs_frozen_validation_metrics.json")


if __name__ == "__main__":
    main()
