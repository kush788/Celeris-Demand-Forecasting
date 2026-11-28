import json
import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.utils.paths import MODELS, REPORTS, DATA_PROCESSED

MODEL_NAME = "global_xgb_final_bss036"

SPIKE_DATES = {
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


def main():
    print("\n========== XGBOOST SPIKE CONTRIBUTION AUDIT ==========")

    df = pd.read_csv(
        REPORTS / "recursive_spike_actual_inputs.csv",
        parse_dates=["Date"],
    )

    source = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
    )
    source["Date"] = pd.to_datetime(source["Date"])

    with open(
        REPORTS / f"{MODEL_NAME}_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    selected = []

    for (sku, region), dates in SPIKE_DATES.items():
        subset = df[
            (df["SKU_ID"] == sku)
            & (df["Region"] == region)
            & (df["Date"].isin(pd.to_datetime(dates)))
        ]
        selected.append(subset)

    sample = pd.concat(selected, ignore_index=True)

    # Restore lifecycle source columns without replacing recursive features.
    lifecycle_columns = [
        column
        for column in ["Launch_Date", "EOL_Date"]
        if column not in sample.columns and column in source.columns
    ]

    source_columns = [
        "Date", "SKU_ID", "Region"
    ] + lifecycle_columns

    sample = sample.merge(
        source[source_columns].drop_duplicates(
            ["Date", "SKU_ID", "Region"]
        ),
        on=["Date", "SKU_ID", "Region"],
        how="left",
        validate="many_to_one",
    )

    print("Selected rows:", len(sample))
    print("Restored lifecycle columns:", lifecycle_columns)
    print(
        "Missing lifecycle values:",
        sample[lifecycle_columns].isna().sum().to_dict()
        if lifecycle_columns else {},
    )

    X, _, _ = prepare_features(
        sample,
        feature_columns=feature_columns,
        category_levels=category_levels,
    )

    model = xgb.XGBRegressor()
    model.load_model(MODELS / f"{MODEL_NAME}.json")

    contributions = model.get_booster().predict(
        xgb.DMatrix(X, enable_categorical=True),
        pred_contribs=True,
    )

    reconstructed = contributions.sum(axis=1)
    difference = np.max(
        np.abs(
            reconstructed - sample["Forecast_Raw"].to_numpy()
        )
    )

    print("Maximum reconstruction difference:", float(difference))

    rows = []

    for i, (_, row) in enumerate(sample.iterrows()):
        values = contributions[i, :-1]
        base_value = contributions[i, -1]

        top_indices = np.argsort(np.abs(values))[::-1][:10]

        print("\n" + "=" * 90)
        print(
            row["SKU_ID"], "|", row["Region"], "|",
            row["Date"].strftime("%Y-%m")
        )
        print("Raw prediction:", round(row["Forecast_Raw"], 2))
        print("Base value:", round(float(base_value), 2))
        print("Top feature contributions:")

        for index in top_indices:
            feature = feature_columns[index]
            contribution = float(values[index])

            print(f"  {feature:<38} {contribution:>12.3f}")

            rows.append({
                "SKU_ID": row["SKU_ID"],
                "Region": row["Region"],
                "Date": row["Date"],
                "Forecast_Raw": row["Forecast_Raw"],
                "Base_Value": float(base_value),
                "Feature": feature,
                "Contribution": contribution,
            })

    output = REPORTS / "recursive_spike_feature_contributions.csv"
    pd.DataFrame(rows).to_csv(output, index=False)

    print("\nSaved:", output)
    print("\nSUCCESS: Feature contribution audit completed.")


if __name__ == "__main__":
    main()
