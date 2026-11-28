import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.models.backtest import (
    TARGET,
    KEYS,
    get_demand_features,
)

from demand_forecasting.models.train_global_model import RANDOM_STATE

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS,
)


# Three separate 12-month forecast windows.
CUTOFFS = [
    pd.Timestamp("2023-10-01"),
    pd.Timestamp("2024-10-01"),
    pd.Timestamp("2025-10-01"),
]

HYBRID_ZERO_THRESHOLD = 0.10


# Final point-in-time-safe feature preparation.
STRICT_CATEGORICAL_COLUMNS = [
    "SKU_ID",
    "Region",
    "Product_Family",
    "Business_Unit",
    "Size_Class",
    "Powertrain_Application",
    "Replaces_SKU",
]

UNKNOWN_CATEGORY = "__UNKNOWN__"


def prepare_features(df, feature_columns=None, category_levels=None):
    """
    Prepare features without recreating retrospective EOL fields.

    Only months_since_launch is derived from lifecycle dates.
    Customer and channel attributes are deliberately excluded.
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    df["months_since_launch"] = (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )

    excluded = [
        "Date",
        "Launch_Date",
        "EOL_Date",
        "SKU_Description",
        TARGET,
        "Customer_Name",
        "Sales_Channel",
        "Lifecycle_Status",
        "has_eol_date",
        "months_to_eol",
    ]

    X = df.drop(columns=excluded, errors="ignore")

    if feature_columns is None:
        feature_columns = X.columns.tolist()

    X = X.reindex(columns=feature_columns)

    if category_levels is None:
        category_levels = {}

        for column in STRICT_CATEGORICAL_COLUMNS:
            if column not in X.columns:
                continue

            values = (
                X[column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            category_levels[column] = sorted(
                set(values) | {UNKNOWN_CATEGORY}
            )

    for column in STRICT_CATEGORICAL_COLUMNS:
        if column not in X.columns:
            continue

        levels = category_levels[column]

        values = (
            X[column]
            .astype("string")
            .fillna(UNKNOWN_CATEGORY)
        )

        values = values.where(
            values.isin(levels),
            UNKNOWN_CATEGORY,
        )

        X[column] = pd.Categorical(
            values,
            categories=levels,
        )

    for column in X.columns:
        if column not in STRICT_CATEGORICAL_COLUMNS:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

    return X, feature_columns, category_levels



# Features excluded because historical availability is unverified.
macro_features = {
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
}

lifecycle_features = {
    "Lifecycle_Status",
    "has_eol_date",
    "months_to_eol",
}


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "Rows": 0,
            "MAE": None,
            "RMSE": None,
            "WAPE_pct": None,
            "Bias": None,
        }

    error = predicted - actual
    denominator = np.abs(actual).sum()

    return {
        "Rows": int(len(actual)),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "WAPE_pct": (
            float(np.abs(error).sum() / denominator * 100)
            if denominator else None
        ),
        "Bias": float(error.sum()),
    }


def train_model(training):

    X_train, feature_columns, category_levels = prepare_features(
        training
    )

    y_train = training[TARGET].astype(float)

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        enable_categorical=True,

        n_estimators=700,
        learning_rate=0.04,
        max_depth=8,
        min_child_weight=10,

        subsample=0.85,
        colsample_bytree=0.85,

        reg_alpha=0.1,
        reg_lambda=5.0,

        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    return model, feature_columns, category_levels


def run_origin(df, cutoff):

    validation_start = cutoff + pd.DateOffset(months=1)
    validation_end = cutoff + pd.DateOffset(months=12)

    print("\n" + "=" * 80)
    print("ROLLING ORIGIN:", cutoff.strftime("%Y-%m"))
    print("=" * 80)

    training = df[df["Date"] <= cutoff].copy()

    validation = df[
        df["Date"].between(validation_start, validation_end)
    ].copy()

    if training.empty or validation.empty:
        raise ValueError(
            f"Empty training or validation data for cutoff {cutoff.date()}."
        )

    if validation[TARGET].isna().any():
        raise ValueError("Validation targets contain missing values.")

    print("Training rows:", len(training))
    print("Validation rows:", len(validation))
    print(
        "Validation period:",
        validation["Date"].min().strftime("%Y-%m"),
        "to",
        validation["Date"].max().strftime("%Y-%m"),
    )

    # Learn model and categorical levels using this origin only.
    print("\nTraining fresh XGBoost model...")

    model, feature_columns, category_levels = train_model(training)

    print("Features:", len(feature_columns))
    print("Categorical levels learned from this origin.")

    # Initialize historical demand using actuals through cutoff.
    history_by_pair = {}

    for (sku, region), group in training.groupby(KEYS, sort=False):

        history_by_pair[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples()
        }

    train_pairs = set(history_by_pair)

    global_start = training["Date"].min()

    # Calculate routing statistics from pre-cutoff data only.
    historical_stats = (
        training.groupby(KEYS)[TARGET]
        .agg(
            Historical_Median="median",
            Zero_Rate=lambda values: (values == 0).mean(),
            Historical_Rows="count",
        )
        .reset_index()
    )

    recursive_history = {
        pair: values.copy()
        for pair, values in history_by_pair.items()
    }

    prediction_frames = []

    for month in sorted(validation["Date"].unique()):

        month = pd.Timestamp(month)

        month_rows = validation[
            validation["Date"] == month
        ].copy()

        dynamic_features = []

        for row in month_rows.itertuples():

            pair = (row.SKU_ID, row.Region)

            history = recursive_history.get(pair, {})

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

        # Replace all recursively generated demand/calendar features.
        for column in dynamic_df.columns:
            month_rows[column] = dynamic_df[column]

        X_month, _, _ = prepare_features(
            month_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        raw_predictions = model.predict(X_month)

        predictions = np.maximum(raw_predictions, 0)

        month_rows["Forecast"] = predictions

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
                    "Forecast",
                    "Pair_Type",
                ]
            ].copy()
        )

        # Only predictions enter future recursive history.
        for row, prediction in zip(
            month_rows.itertuples(),
            predictions,
        ):

            pair = (row.SKU_ID, row.Region)

            if pair not in recursive_history:
                recursive_history[pair] = {}

            recursive_history[pair][month] = float(prediction)

        print(
            month.strftime("%Y-%m"),
            "| rows:",
            len(month_rows),
            "| predictions:",
            len(predictions),
        )

    results = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    results["Origin"] = cutoff.strftime("%Y-%m")

    results = results.merge(
        historical_stats,
        on=KEYS,
        how="left",
        validate="many_to_one",
    )

    # Route established pairs with <=10% historical zero demand
    # to their historical median. Cold-start pairs stay recursive.
    use_median = (
        (results["Pair_Type"] == "ESTABLISHED") &
        (results["Zero_Rate"] <= HYBRID_ZERO_THRESHOLD)
    )

    results["Hybrid_Forecast"] = np.where(
        use_median,
        results["Historical_Median"],
        results["Forecast"],
    )

    results["Routed_To_Median"] = use_median

    print("\nOrigin complete.")
    print("Established pairs:", len(train_pairs))
    print("Validation pairs:", results[KEYS].drop_duplicates().shape[0])
    print("Rows routed to median:", int(use_median.sum()))

    return results


def main():

    print("\n========== MULTI-ORIGIN STRICT-FEATURE HYBRID BACKTEST ==========")

    df = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    # ------------------------------------------------
    # STRICT FEATURE POLICY
    # ------------------------------------------------

    # Event announcement dates are unavailable.
    event_features = {
        column for column in df.columns
        if column.startswith("event_")
    }

    customer_channel_features = {
        "Customer_Name",
        "Sales_Channel",
    }

    excluded_features = (
        macro_features |
        lifecycle_features |
        event_features |
        customer_channel_features
    )

    excluded_features = sorted(
        column for column in excluded_features
        if column in df.columns
    )

    print("\\n========== STRICT FEATURE POLICY ==========")
    print("Features removed:", len(excluded_features))

    for column in excluded_features:
        print(" -", column)

    df = df.drop(columns=excluded_features)

    print("\\nRemaining source columns:", len(df.columns))

    all_results = []

    for cutoff in CUTOFFS:

        origin_results = run_origin(df, cutoff)

        all_results.append(origin_results)

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # ------------------------------------------------
    # Overall metrics by origin and pair type.
    # ------------------------------------------------

    summary_rows = []

    for (origin, pair_type), group in results.groupby(
        ["Origin", "Pair_Type"]
    ):

        methods = {
            "RECURSIVE": "Forecast",
            "HYBRID": "Hybrid_Forecast",
        }

        # Historical median is meaningful only for established pairs.
        if pair_type == "ESTABLISHED":
            methods["HISTORICAL_MEDIAN"] = "Historical_Median"

        for method, prediction_column in methods.items():

            metric_values = calculate_metrics(
                group[TARGET],
                group[prediction_column],
            )

            summary_rows.append({
                "Origin": origin,
                "Pair_Type": pair_type,
                "Method": method,
                **metric_values,
            })

    summary = pd.DataFrame(summary_rows)

    # ------------------------------------------------
    # Pair-level hybrid versus recursive comparison.
    # ------------------------------------------------

    pair_rows = []

    established = results[
        results["Pair_Type"] == "ESTABLISHED"
    ]

    for (origin, sku, region), group in established.groupby(
        ["Origin", "SKU_ID", "Region"]
    ):

        actual = group[TARGET].to_numpy()
        recursive = group["Forecast"].to_numpy()
        hybrid = group["Hybrid_Forecast"].to_numpy()

        pair_rows.append({
            "Origin": origin,
            "SKU_ID": sku,
            "Region": region,
            "Zero_Rate": group["Zero_Rate"].iloc[0],
            "Routed_To_Median": bool(
                group["Routed_To_Median"].iloc[0]
            ),
            "Recursive_MAE": np.abs(recursive - actual).mean(),
            "Hybrid_MAE": np.abs(hybrid - actual).mean(),
            "Hybrid_Win": (
                np.abs(hybrid - actual).mean()
                < np.abs(recursive - actual).mean()
            ),
            "Hybrid_Loss": (
                np.abs(hybrid - actual).mean()
                > np.abs(recursive - actual).mean()
            ),
        })

    pair_results = pd.DataFrame(pair_rows)

    # ------------------------------------------------
    # Aggregate all origins.
    # ------------------------------------------------

    aggregate_rows = []

    for pair_type, group in results.groupby("Pair_Type"):

        for method, prediction_column in [
            ("RECURSIVE", "Forecast"),
            ("HYBRID", "Hybrid_Forecast"),
        ]:

            aggregate_rows.append({
                "Pair_Type": pair_type,
                "Method": method,
                **calculate_metrics(
                    group[TARGET],
                    group[prediction_column],
                ),
            })

        if pair_type == "ESTABLISHED":

            aggregate_rows.append({
                "Pair_Type": pair_type,
                "Method": "HISTORICAL_MEDIAN",
                **calculate_metrics(
                    group[TARGET],
                    group["Historical_Median"],
                ),
            })

    aggregate = pd.DataFrame(aggregate_rows)

    # ------------------------------------------------
    # Save independent experiment outputs.
    # ------------------------------------------------

    results.to_csv(
        REPORTS / "rolling_origin_final_policy_predictions.csv",
        index=False,
    )

    summary.to_csv(
        REPORTS / "rolling_origin_final_policy_metrics_by_origin.csv",
        index=False,
    )

    pair_results.to_csv(
        REPORTS / "rolling_origin_final_policy_pair_metrics.csv",
        index=False,
    )

    aggregate.to_csv(
        REPORTS / "rolling_origin_final_policy_aggregate_metrics.csv",
        index=False,
    )

    report = {
        "origins": [str(cutoff.date()) for cutoff in CUTOFFS],
        "validation_months_per_origin": 12,
        "hybrid_zero_threshold": HYBRID_ZERO_THRESHOLD,
        "feature_policy": "FINAL_POLICY_NO_MACRO_EVENTS_RETROSPECTIVE_EOL_CUSTOMER_CHANNEL",
        "excluded_features": excluded_features,
        "total_prediction_rows": int(len(results)),
        "origin_metrics": summary.to_dict(orient="records"),
        "aggregate_metrics": aggregate.to_dict(orient="records"),
        "established_pair_count_by_origin": (
            pair_results.groupby("Origin").size().to_dict()
        ),
        "pair_level_results": {
            "pairs": int(len(pair_results)),
            "hybrid_wins": int(pair_results["Hybrid_Win"].sum()),
            "hybrid_losses": int(pair_results["Hybrid_Loss"].sum()),
            "ties": int(
                (
                    ~pair_results["Hybrid_Win"] &
                    ~pair_results["Hybrid_Loss"]
                ).sum()
            ),
            "routed_to_median": int(
                pair_results["Routed_To_Median"].sum()
            ),
        },
    }

    with open(
        REPORTS / "rolling_origin_final_policy_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== METRICS BY ORIGIN ==========")
    print(summary.round(3).to_string(index=False))

    print("\n========== AGGREGATE METRICS ==========")
    print(aggregate.round(3).to_string(index=False))

    print("\n========== PAIR-LEVEL RESULTS ==========")
    print("Pairs:", len(pair_results))
    print("Hybrid wins:", int(pair_results["Hybrid_Win"].sum()))
    print("Hybrid losses:", int(pair_results["Hybrid_Loss"].sum()))
    print(
        "Ties:",
        int(
            (
                ~pair_results["Hybrid_Win"] &
                ~pair_results["Hybrid_Loss"]
            ).sum()
        ),
    )
    print(
        "Pairs routed to median:",
        int(pair_results["Routed_To_Median"].sum()),
    )

    print("\nSaved rolling-origin reports.")


if __name__ == "__main__":
    main()

