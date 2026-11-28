import json
import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.backtest import get_demand_features
from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    MODELS,
    REPORTS,
)

MODEL_NAME = "global_xgb_final_bss036"
KEYS = ["SKU_ID", "Region"]
DYNAMIC_EXTRA = {"month_sin", "month_cos", "year_index"}

TARGET_PAIRS = {
    ("PTC-078", "Latin America"),
    ("BSS-080", "North America"),
    ("PTC-078", "Asia Pacific"),
    ("BSS-080", "Latin America"),
    ("BSS-008", "North America"),
}


def main():
    print("\n========== RECURSIVE INPUT SPIKE AUDIT ==========")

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

    train_pairs = set(
        train[KEYS].drop_duplicates().itertuples(
            index=False, name=None
        )
    )

    established = test[
        test[KEYS].apply(
            lambda row: (row["SKU_ID"], row["Region"]) in train_pairs,
            axis=1,
        )
    ].copy()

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
        if column.startswith("demand_")
        or column in DYNAMIC_EXTRA
    ]

    static_columns = [
        column for column in feature_columns
        if column not in dynamic_columns
    ]

    captured = []

    for month in sorted(established["Date"].unique()):
        month = pd.Timestamp(month)

        month_rows = established[
            established["Date"] == month
        ].copy()

        dynamic_features = []

        for row in month_rows.itertuples():
            pair = (row.SKU_ID, row.Region)
            history = history_by_pair.get(pair, {})

            dynamic_features.append(
                get_demand_features(history, month, global_start)
            )

        dynamic_df = pd.DataFrame(dynamic_features)

        for column in dynamic_columns:
            month_rows[column] = dynamic_df[column].to_numpy()

        X_month, _, _ = prepare_features(
            month_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        raw_predictions = model.predict(X_month)
        clipped_predictions = np.maximum(raw_predictions, 0)

        for index, (_, row) in enumerate(month_rows.iterrows()):
            pair = (row["SKU_ID"], row["Region"])

            if pair not in TARGET_PAIRS:
                continue

            record = {
                "Date": month,
                "SKU_ID": row["SKU_ID"],
                "Region": row["Region"],
                "Forecast_Raw": float(raw_predictions[index]),
                "Forecast": float(clipped_predictions[index]),
            }

            for column in dynamic_columns + static_columns:
                if column in month_rows.columns:
                    record[column] = row[column]

            captured.append(record)

        # Preserve the original recursive feedback behavior.
        for row, prediction in zip(
            month_rows.itertuples(),
            clipped_predictions,
        ):
            pair = (row.SKU_ID, row.Region)
            history_by_pair.setdefault(pair, {})
            history_by_pair[pair][month] = float(prediction)

        print(month.strftime("%Y-%m"), "| processed:", len(month_rows))

    result = pd.DataFrame(captured).sort_values(
        ["SKU_ID", "Region", "Date"]
    )

    output_path = REPORTS / "recursive_spike_actual_inputs.csv"
    result.to_csv(output_path, index=False)

    print("\n========== AUDIT SUMMARY ==========")
    print("Captured rows:", len(result))
    print("Pairs:", result[KEYS].drop_duplicates().shape[0])
    print("Date range:", result["Date"].min(), "to", result["Date"].max())
    print("\nMaximum forecasts by pair:")
    print(
        result.groupby(KEYS)["Forecast"]
        .agg(["count", "mean", "median", "max"])
        .to_string()
    )

    print("\nSaved:", output_path)
    print("\nSUCCESS: Existing forecast files were not modified.")


if __name__ == "__main__":
    main()
