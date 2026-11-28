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
DYNAMIC_PREFIXES = ("demand_",)
DYNAMIC_EXTRA = {"month_sin", "month_cos", "year_index"}


def main():
    print("\n========== ESTABLISHED-PAIR RECURSIVE FORECAST ==========")

    train = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features_final_bss036.parquet"
    )

    test = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
    )

    train["Date"] = pd.to_datetime(train["Date"])
    test["Date"] = pd.to_datetime(test["Date"])

    # Load the full-history final model and its matching metadata.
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

    # Established pairs are those with actual training history.
    train_pairs = set(
        train[KEYS].drop_duplicates().itertuples(
            index=False, name=None
        )
    )

    test["Pair_Type"] = [
        "ESTABLISHED" if pair in train_pairs else "COLD_START"
        for pair in test[KEYS].itertuples(index=False, name=None)
    ]

    established = test[
        test["Pair_Type"] == "ESTABLISHED"
    ].copy()

    expected_pairs = established[KEYS].drop_duplicates()

    print("Training pairs:", len(train_pairs))
    print("Established test pairs:", len(expected_pairs))
    print("Established test rows:", len(established))
    print("Test months:", established["Date"].nunique())

    if len(established) != 58102:
        raise ValueError(
            f"Expected 58102 established rows, got {len(established)}"
        )

    if len(expected_pairs) != 3058:
        raise ValueError(
            f"Expected 3058 established pairs, got {len(expected_pairs)}"
        )

    # Initialize each pair's history using actual training observations.
    history_by_pair = {}

    for (sku, region), group in train.groupby(KEYS, sort=False):
        history_by_pair[(sku, region)] = {
            pd.Timestamp(row.Date): float(row.Units_Sold)
            for row in group.itertuples()
        }

    global_start = train["Date"].min()

    dynamic_columns = [
        column
        for column in feature_columns
        if column.startswith(DYNAMIC_PREFIXES)
        or column in DYNAMIC_EXTRA
    ]

    prediction_frames = []
    forecast_months = sorted(established["Date"].unique())

    print("\nStarting recursive forecasting...")

    for month in forecast_months:
        month = pd.Timestamp(month)

        month_rows = established[
            established["Date"] == month
        ].copy()

        # Recalculate demand features from actuals and prior predictions.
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

        dynamic_df = pd.DataFrame(dynamic_features)

        for column in dynamic_columns:
            if column not in dynamic_df.columns:
                raise ValueError(
                    f"Missing dynamic feature: {column}"
                )

            month_rows[column] = dynamic_df[column].to_numpy()

        # Apply exactly the category levels used during final training.
        X_month, _, _ = prepare_features(
            month_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        raw_predictions = model.predict(X_month)
        clipped_predictions = np.maximum(raw_predictions, 0)

        month_rows["Forecast_Raw"] = raw_predictions
        month_rows["Units_Sold_Forecast"] = clipped_predictions
        month_rows["Forecast_Method"] = "FINAL_XGBOOST_RECURSIVE"
        month_rows["Pair_Type"] = "ESTABLISHED"

        prediction_frames.append(
            month_rows[
                [
                    "Date",
                    "SKU_ID",
                    "Region",
                    "Forecast_Raw",
                    "Units_Sold_Forecast",
                    "Forecast_Method",
                    "Pair_Type",
                ]
            ].copy()
        )

        # Append predictions, never future actual sales.
        for row, prediction in zip(
            month_rows.itertuples(),
            clipped_predictions,
        ):
            pair = (row.SKU_ID, row.Region)

            if pair not in history_by_pair:
                history_by_pair[pair] = {}

            history_by_pair[pair][month] = float(prediction)

        print(
            month.strftime("%Y-%m"),
            "| rows:", len(month_rows),
            "| predictions:", len(clipped_predictions),
        )

    results = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    # Validate exact key coverage.
    if results.duplicated(["Date", "SKU_ID", "Region"]).any():
        raise ValueError("Duplicate forecast keys detected.")

    expected_keys = set(
        established[["Date", "SKU_ID", "Region"]]
        .itertuples(index=False, name=None)
    )

    actual_keys = set(
        results[["Date", "SKU_ID", "Region"]]
        .itertuples(index=False, name=None)
    )

    if expected_keys != actual_keys:
        raise ValueError("Forecast keys do not match established test keys.")

    if results["Units_Sold_Forecast"].isna().any():
        raise ValueError("Missing forecast values detected.")

    if (results["Units_Sold_Forecast"] < 0).any():
        raise ValueError("Negative clipped forecasts detected.")

    if len(results) != 58102:
        raise ValueError("Unexpected final established forecast row count.")

    output_path = (
        DATA_FORECASTS
        / "established_xgb_recursive_forecasts_final_bss036.csv"
    )

    results.to_csv(output_path, index=False)

    summary = {
        "model": MODEL_NAME,
        "forecast_method": "FINAL_XGBOOST_RECURSIVE",
        "forecast_rows": int(len(results)),
        "unique_sku_region_pairs": int(
            results[KEYS].drop_duplicates().shape[0]
        ),
        "forecast_months": int(results["Date"].nunique()),
        "forecast_start": str(results["Date"].min().date()),
        "forecast_end": str(results["Date"].max().date()),
        "duplicate_keys": int(
            results.duplicated(["Date", "SKU_ID", "Region"]).sum()
        ),
        "missing_forecasts": int(
            results["Units_Sold_Forecast"].isna().sum()
        ),
        "negative_forecasts": int(
            (results["Units_Sold_Forecast"] < 0).sum()
        ),
        "raw_forecast_min": float(results["Forecast_Raw"].min()),
        "raw_forecast_max": float(results["Forecast_Raw"].max()),
        "forecast_min": float(results["Units_Sold_Forecast"].min()),
        "forecast_max": float(results["Units_Sold_Forecast"].max()),
        "forecast_mean": float(results["Units_Sold_Forecast"].mean()),
        "forecast_median": float(results["Units_Sold_Forecast"].median()),
        "output": str(output_path),
    }

    report_path = (
        REPORTS / "established_xgb_recursive_forecast_final_bss036.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== ESTABLISHED FORECAST SUMMARY ==========")
    print(json.dumps(summary, indent=4))
    print("\nSaved forecasts:", output_path)
    print("Saved report:", report_path)


if __name__ == "__main__":
    main()
