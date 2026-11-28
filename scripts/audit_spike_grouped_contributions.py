import json
import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.utils.paths import MODELS, REPORTS, DATA_PROCESSED

MODEL = "global_xgb_final_bss036"

SPIKES = {
    ("BSS-080", "North America"): [
        "2027-08-01", "2027-09-01", "2027-11-01", "2027-12-01"
    ],
    ("PTC-078", "Latin America"): [
        "2027-02-01", "2027-05-01", "2027-11-01"
    ],
    ("PTC-078", "Asia Pacific"): [
        "2027-08-01", "2028-02-01", "2028-05-01"
    ],
    ("BSS-080", "Latin America"): [
        "2026-11-01", "2027-09-01", "2028-04-01"
    ],
    ("BSS-008", "North America"): [
        "2026-11-01", "2027-01-01", "2027-07-01"
    ],
}

DEMAND_FEATURES = {
    "demand_lag_1", "demand_lag_2", "demand_lag_3",
    "demand_lag_6", "demand_lag_12",
    "demand_rolling_mean_3", "demand_rolling_std_3",
    "demand_rolling_count_3",
    "demand_rolling_mean_6", "demand_rolling_std_6",
    "demand_rolling_count_6",
    "demand_rolling_mean_12", "demand_rolling_std_12",
    "demand_rolling_count_12",
    "demand_history_count", "demand_history_mean",
    "demand_lag_1_missing", "demand_lag_12_missing",
}

CATEGORICAL_FEATURES = {
    "SKU_ID", "Region", "Product_Family", "Business_Unit",
    "Customer_Name", "Sales_Channel", "Size_Class",
    "Powertrain_Application", "Replaces_SKU", "Lifecycle_Status",
}

LIFECYCLE_FEATURES = {
    "months_since_launch", "months_to_eol",
    "is_pre_launch", "is_post_eol",
}


def feature_group(name):
    if name in DEMAND_FEATURES:
        return "DEMAND_HISTORY"
    if name in CATEGORICAL_FEATURES:
        return "CATEGORICAL_IDENTITY"
    if name in LIFECYCLE_FEATURES:
        return "LIFECYCLE"
    if name in {"Date", "Year", "Month", "month_sin", "month_cos", "year_index"}:
        return "CALENDAR"
    return "EXTERNAL_OR_OTHER"


def main():
    audit = pd.read_csv(
        REPORTS / "recursive_spike_actual_inputs.csv",
        parse_dates=["Date"],
    )

    source = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
    )
    source["Date"] = pd.to_datetime(source["Date"])

    selected = []
    for (sku, region), dates in SPIKES.items():
        selected.append(
            audit[
                (audit["SKU_ID"] == sku)
                & (audit["Region"] == region)
                & (audit["Date"].isin(pd.to_datetime(dates)))
            ]
        )

    sample = pd.concat(selected, ignore_index=True)

    sample = sample.merge(
        source[
            ["Date", "SKU_ID", "Region", "Launch_Date", "EOL_Date"]
        ].drop_duplicates(["Date", "SKU_ID", "Region"]),
        on=["Date", "SKU_ID", "Region"],
        how="left",
        validate="many_to_one",
    )

    with open(REPORTS / f"{MODEL}_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    features = metadata["feature_columns"]

    X, _, _ = prepare_features(
        sample,
        feature_columns=features,
        category_levels=metadata["category_levels"],
    )

    model = xgb.XGBRegressor()
    model.load_model(MODELS / f"{MODEL}.json")

    contrib = model.get_booster().predict(
        xgb.DMatrix(X, enable_categorical=True),
        pred_contribs=True,
    )

    print("Rows:", len(sample))
    print("Reconstruction max error:", np.max(
        np.abs(contrib.sum(axis=1) - sample["Forecast_Raw"].to_numpy())
    ))

    all_rows = []
    group_rows = []

    for i, (_, row) in enumerate(sample.iterrows()):
        values = contrib[i, :-1]

        detail = pd.DataFrame({
            "Feature": features,
            "Contribution": values,
        })
        detail["Group"] = detail["Feature"].map(feature_group)
        detail["SKU_ID"] = row["SKU_ID"]
        detail["Region"] = row["Region"]
        detail["Date"] = row["Date"]
        detail["Forecast_Raw"] = row["Forecast_Raw"]
        all_rows.append(detail)

        grouped = detail.groupby("Group")["Contribution"].sum()

        record = {
            "SKU_ID": row["SKU_ID"],
            "Region": row["Region"],
            "Date": row["Date"],
            "Forecast_Raw": row["Forecast_Raw"],
            "Base_Value": contrib[i, -1],
        }

        for group in [
            "DEMAND_HISTORY", "CATEGORICAL_IDENTITY",
            "LIFECYCLE", "CALENDAR", "EXTERNAL_OR_OTHER"
        ]:
            record[group] = grouped.get(group, 0.0)

        group_rows.append(record)

    full = pd.concat(all_rows, ignore_index=True)
    grouped = pd.DataFrame(group_rows)

    full.to_csv(
        REPORTS / "recursive_spike_all_feature_contributions.csv",
        index=False,
    )
    grouped.to_csv(
        REPORTS / "recursive_spike_grouped_contributions.csv",
        index=False,
    )

    print("\n========== GROUPED CONTRIBUTIONS ==========")
    columns = [
        "SKU_ID", "Region", "Date", "Forecast_Raw",
        "DEMAND_HISTORY", "CATEGORICAL_IDENTITY",
        "LIFECYCLE", "CALENDAR", "EXTERNAL_OR_OTHER",
    ]
    print(grouped[columns].round(2).to_string(index=False))

    print("\nSaved full contributions and grouped contributions.")
    print("SUCCESS")


if __name__ == "__main__":
    main()
