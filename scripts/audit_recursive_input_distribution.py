import json
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

DYNAMIC_FEATURES = [
    "demand_lag_1", "demand_lag_2", "demand_lag_3",
    "demand_lag_6", "demand_lag_12",
    "demand_rolling_mean_3", "demand_rolling_mean_6",
    "demand_rolling_mean_12",
    "demand_history_mean",
]

SPIKE_DATES = {
    ("BSS-080", "North America"): ["2027-09-01", "2027-12-01"],
    ("PTC-078", "Latin America"): ["2027-02-01", "2027-05-01"],
    ("PTC-078", "Asia Pacific"): ["2027-08-01", "2028-02-01"],
    ("BSS-080", "Latin America"): ["2026-11-01", "2027-09-01"],
    ("BSS-008", "North America"): ["2026-11-01", "2027-07-01"],
}


def percentile_rank(values, value):
    values = pd.to_numeric(values, errors="coerce").dropna()

    if len(values) == 0 or pd.isna(value):
        return np.nan

    return 100 * (values <= value).mean()


def main():
    print("\n========== RECURSIVE INPUT DISTRIBUTION AUDIT ==========")

    recursive = pd.read_csv(
        REPORTS / "recursive_spike_actual_inputs.csv",
        parse_dates=["Date"],
    )

    train = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features_final_bss036.parquet"
    )

    train["Date"] = pd.to_datetime(train["Date"])

    selected = []

    for (sku, region), dates in SPIKE_DATES.items():
        subset = recursive[
            (recursive["SKU_ID"] == sku)
            & (recursive["Region"] == region)
            & (recursive["Date"].isin(pd.to_datetime(dates)))
        ]
        selected.append(subset)

    sample = pd.concat(selected, ignore_index=True)

    results = []

    for _, row in sample.iterrows():
        sku = row["SKU_ID"]
        region = row["Region"]

        pair_train = train[
            (train["SKU_ID"] == sku)
            & (train["Region"] == region)
        ]

        sku_train = train[train["SKU_ID"] == sku]

        print("\n" + "=" * 100)
        print(
            sku, "|", region, "|",
            row["Date"].strftime("%Y-%m"),
            "| Forecast:", round(row["Forecast_Raw"], 2)
        )

        for feature in DYNAMIC_FEATURES:
            value = pd.to_numeric(
                pd.Series([row[feature]]), errors="coerce"
            ).iloc[0]

            pair_values = pair_train[feature]
            sku_values = sku_train[feature]
            global_values = train[feature]

            pair_pct = percentile_rank(pair_values, value)
            sku_pct = percentile_rank(sku_values, value)
            global_pct = percentile_rank(global_values, value)

            pair_max = pd.to_numeric(
                pair_values, errors="coerce"
            ).max()

            print(
                f"{feature:<28} value={value:>10.2f} "
                f"pair_pct={pair_pct:>6.1f} "
                f"sku_pct={sku_pct:>6.1f} "
                f"global_pct={global_pct:>6.1f} "
                f"pair_max={pair_max:>10.2f}"
            )

            results.append({
                "SKU_ID": sku,
                "Region": region,
                "Date": row["Date"],
                "Forecast_Raw": row["Forecast_Raw"],
                "Feature": feature,
                "Value": value,
                "Pair_Percentile": pair_pct,
                "SKU_Percentile": sku_pct,
                "Global_Percentile": global_pct,
                "Pair_Training_Max": pair_max,
            })

    output = REPORTS / "recursive_input_distribution_audit.csv"
    pd.DataFrame(results).to_csv(output, index=False)

    print("\nSaved:", output)
    print("\nSUCCESS: Recursive input distribution audit completed.")


if __name__ == "__main__":
    main()
