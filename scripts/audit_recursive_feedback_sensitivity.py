import json
import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.backtest import get_demand_features
from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_FORECASTS,
    MODELS,
    REPORTS,
)

MODEL_NAME = "global_xgb_final_bss036"
KEYS = ["SKU_ID", "Region"]

SELECTED_PAIRS = [
    ("BSS-080", "North America"),
    ("PTC-078", "Latin America"),
    ("PTC-078", "Asia Pacific"),
    ("BSS-080", "Latin America"),
    ("BSS-008", "North America"),
]

DYNAMIC_PREFIXES = ("demand_",)
DYNAMIC_EXTRA = {"month_sin", "month_cos", "year_index"}


def main():
    print("\n========== RECURSIVE FEEDBACK SENSITIVITY AUDIT ==========")

    train = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features_final_bss036.parquet"
    )
    test = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
    )

    train["Date"] = pd.to_datetime(train["Date"])
    test["Date"] = pd.to_datetime(test["Date"])

    model = xgb.XGBRegressor()
    model.load_model(MODELS / f"{MODEL_NAME}.json")

    with open(
        REPORTS / f"{MODEL_NAME}_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    selected = test[
        test.apply(
            lambda row: (row["SKU_ID"], row["Region"]) in SELECTED_PAIRS,
            axis=1,
        )
    ].copy()

    if selected[KEYS].drop_duplicates().shape[0] != len(SELECTED_PAIRS):
        raise ValueError("One or more selected pairs are missing from test data.")

    selected["Pair_Type"] = "ESTABLISHED"

    dynamic_columns = [
        column
        for column in feature_columns
        if column.startswith(DYNAMIC_PREFIXES)
        or column in DYNAMIC_EXTRA
    ]

    global_start = train["Date"].min()
    forecast_months = sorted(selected["Date"].unique())

    def initialize_history():
        histories = {}

        for (sku, region), group in train.groupby(KEYS, sort=False):
            histories[(sku, region)] = {
                pd.Timestamp(row.Date): float(row.Units_Sold)
                for row in group.itertuples()
            }

        return histories

    def run_scenario(feed_predictions):
        histories = initialize_history()
        frames = []

        for month in forecast_months:
            month = pd.Timestamp(month)
            month_rows = selected[
                selected["Date"] == month
            ].copy()

            dynamic_features = []

            for row in month_rows.itertuples():
                pair = (row.SKU_ID, row.Region)
                history = histories.get(pair, {})

                dynamic_features.append(
                    get_demand_features(history, month, global_start)
                )

            dynamic_df = pd.DataFrame(dynamic_features)

            for column in dynamic_columns:
                if column not in dynamic_df.columns:
                    raise ValueError(f"Missing dynamic feature: {column}")

                month_rows[column] = dynamic_df[column].to_numpy()

            X_month, _, _ = prepare_features(
                month_rows,
                feature_columns=feature_columns,
                category_levels=category_levels,
            )

            predictions = np.maximum(model.predict(X_month), 0)

            month_rows["Forecast"] = predictions
            frames.append(
                month_rows[
                    ["Date", "SKU_ID", "Region", "Forecast"]
                ].copy()
            )

            if feed_predictions:
                for row, prediction in zip(
                    month_rows.itertuples(),
                    predictions,
                ):
                    pair = (row.SKU_ID, row.Region)
                    histories.setdefault(pair, {})[month] = float(prediction)

        return pd.concat(frames, ignore_index=True)

    print("Running original recursive scenario...")
    recursive = run_scenario(feed_predictions=True)
    recursive["Scenario"] = "RECURSIVE"

    print("Running frozen actual-history scenario...")
    frozen = run_scenario(feed_predictions=False)
    frozen["Scenario"] = "FROZEN_ACTUAL_HISTORY"

    comparison = recursive.merge(
        frozen,
        on=["Date", "SKU_ID", "Region"],
        suffixes=("_Recursive", "_Frozen"),
        validate="one_to_one",
    )

    existing_path = (
        DATA_FORECASTS
        / "established_xgb_recursive_forecasts_final_bss036.csv"
    )
    existing = pd.read_csv(existing_path, parse_dates=["Date"])

    comparison = comparison.merge(
        existing[
            ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
        ],
        on=["Date", "SKU_ID", "Region"],
        how="left",
        validate="one_to_one",
    )

    comparison["Recursive_Reproduction_Error"] = (
        comparison["Forecast_Recursive"]
        - comparison["Units_Sold_Forecast"]
    )

    comparison["Frozen_minus_Recursive"] = (
        comparison["Forecast_Frozen"]
        - comparison["Forecast_Recursive"]
    )

    comparison["Absolute_Feedback_Impact"] = (
        comparison["Frozen_minus_Recursive"].abs()
    )

    output_path = REPORTS / "recursive_feedback_sensitivity_audit.csv"
    comparison.to_csv(output_path, index=False)

    summary = (
        comparison.groupby(KEYS)
        .agg(
            Months=("Date", "nunique"),
            Recursive_Mean=("Forecast_Recursive", "mean"),
            Recursive_Max=("Forecast_Recursive", "max"),
            Frozen_Mean=("Forecast_Frozen", "mean"),
            Frozen_Max=("Forecast_Frozen", "max"),
            Mean_Absolute_Feedback_Impact=(
                "Absolute_Feedback_Impact", "mean"
            ),
            Max_Absolute_Feedback_Impact=(
                "Absolute_Feedback_Impact", "max"
            ),
            Max_Reproduction_Error=(
                "Recursive_Reproduction_Error",
                lambda values: values.abs().max(),
            ),
        )
        .reset_index()
    )

    summary_path = REPORTS / "recursive_feedback_sensitivity_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n========== PAIR-LEVEL SENSITIVITY SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\n========== REPRODUCTION CHECK ==========")
    print(
        "Maximum absolute difference from saved recursive forecast:",
        comparison["Recursive_Reproduction_Error"].abs().max(),
    )
    print(
        "Rows compared:",
        len(comparison),
    )
    print(
        "Missing saved forecasts:",
        comparison["Units_Sold_Forecast"].isna().sum(),
    )

    print("\nSaved detailed audit:", output_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
