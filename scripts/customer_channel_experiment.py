import pandas as pd

import rolling_origin_strict_backtest as strict

from demand_forecasting.cleaning.attribute_normalization import (
    normalize_customer_name,
    normalize_sales_channel,
)

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS,
)

def summarize(results, variant_name):

    rows = []

    for (origin, pair_type), group in results.groupby(
        ["Origin", "Pair_Type"]
    ):

        methods = {
            "RECURSIVE": "Forecast",
            "HYBRID": "Hybrid_Forecast",
        }

        if pair_type == "ESTABLISHED":
            methods["HISTORICAL_MEDIAN"] = "Historical_Median"

        for method, column in methods.items():
            metrics = strict.calculate_metrics(
                group[strict.TARGET],
                group[column],
            )

            rows.append({
                "Variant": variant_name,
                "Origin": origin,
                "Pair_Type": pair_type,
                "Method": method,
                **metrics,
            })

    return pd.DataFrame(rows)


def main():

    print("\n========== CUSTOMER / CHANNEL FEATURE EXPERIMENT ==========")

    df = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    # Apply the strict feature policy used in the previous experiment.
    event_features = {
        c for c in df.columns if c.startswith("event_")
    }

    excluded = (
        strict.macro_features
        | strict.lifecycle_features
        | event_features
    )

    excluded = [c for c in excluded if c in df.columns]
    df = df.drop(columns=excluded)

    print("Strict features removed:", len(excluded))

    # Canonicalize the two attributes.
    df["Customer_Name"] = df["Customer_Name"].apply(
        normalize_customer_name
    )

    df["Sales_Channel"] = df["Sales_Channel"].apply(
        normalize_sales_channel
    )

    print("Normalized customer categories:",
          df["Customer_Name"].nunique())
    print("Normalized channel categories:",
          df["Sales_Channel"].nunique())

    variants = {
        "A_BASELINE_NO_CUSTOMER_CHANNEL": df.drop(
            columns=["Customer_Name", "Sales_Channel"]
        ).copy(),

        "B_CUSTOMER_NAME_ONLY": df.drop(
            columns=["Sales_Channel"]
        ).copy(),

        "C_SALES_CHANNEL_ONLY": df.drop(
            columns=["Customer_Name"]
        ).copy(),

        "D_BOTH_CUSTOMER_AND_CHANNEL": df.copy(),
    }

    all_predictions = []
    all_metrics = []

    for variant_name, variant_df in variants.items():

        print("\n" + "=" * 80)
        print("RUNNING:", variant_name)
        print("=" * 80)

        origin_results = []

        for cutoff in strict.CUTOFFS:
            result = strict.run_origin(variant_df, cutoff)
            origin_results.append(result)

        predictions = pd.concat(
            origin_results,
            ignore_index=True,
        )

        predictions["Variant"] = variant_name

        metrics = summarize(predictions, variant_name)

        all_predictions.append(predictions)
        all_metrics.append(metrics)

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)

    aggregate = (
        metrics.groupby(
            ["Variant", "Pair_Type", "Method"],
            as_index=False,
        )
        .apply(
            lambda g: pd.Series({
                "MAE": (
                    (g["MAE"] * g["Rows"]).sum()
                    / g["Rows"].sum()
                ),
                "Rows": g["Rows"].sum(),
            }),
            include_groups=False,
        )
        .reset_index(drop=True)
    )

    REPORTS.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        REPORTS / "customer_channel_experiment_predictions.csv",
        index=False,
    )

    metrics.to_csv(
        REPORTS / "customer_channel_experiment_metrics.csv",
        index=False,
    )

    aggregate.to_csv(
        REPORTS / "customer_channel_experiment_aggregate.csv",
        index=False,
    )

    print("\n========== AGGREGATE RESULTS ==========")
    print(aggregate.to_string(index=False))

    print("\nSaved experiment reports in:", REPORTS)


if __name__ == "__main__":
    main()
