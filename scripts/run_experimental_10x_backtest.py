
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.features.build_demand_lags import (
    build_calendar_lags,
)

from demand_forecasting.models.train_global_model import (
    prepare_features,
)

from demand_forecasting.models.backtest import (
    calculate_metrics,
    get_demand_features,
)

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    MODELS,
    REPORTS,
)


# ============================================================
# CONFIGURATION
# ============================================================

CUTOFF_DATE = pd.Timestamp("2025-10-01")
VALIDATION_START = pd.Timestamp("2025-11-01")
VALIDATION_END = pd.Timestamp("2026-10-01")

TARGET = "Units_Sold"
KEYS = ["Date", "SKU_ID", "Region"]

EXPERIMENT_NAME = "experimental_10x"

# Separate output paths. Baseline files are never overwritten.
BASE_PATH = (
    DATA_PROCESSED / "train_modeling_base.parquet"
)

TEST_PATH = (
    DATA_PROCESSED / "test_modeling_base.parquet"
)

PROPOSAL_PATH = (
    REPORTS / "quantity_scaling_10x_correction_proposal.csv"
)

EXPERIMENTAL_BASE_PATH = (
    DATA_PROCESSED /
    "train_modeling_base_experimental_10x.parquet"
)

EXPERIMENTAL_FEATURE_PATH = (
    DATA_PROCESSED /
    "train_demand_features_experimental_10x.parquet"
)

MODEL_PATH = (
    MODELS / "global_xgb_experimental_10x.json"
)

METADATA_PATH = (
    REPORTS / "global_xgb_experimental_10x_metadata.json"
)

PREDICTION_PATH = (
    REPORTS / "global_xgb_recursive_backtest_experimental_10x.csv"
)

METRICS_PATH = (
    REPORTS / "global_xgb_recursive_backtest_experimental_10x_metrics.json"
)

AUDIT_PATH = (
    REPORTS / "experimental_10x_backtest_audit.json"
)


# ============================================================
# STEP 1: LOAD AND VALIDATE PROPOSALS
# ============================================================

def create_experimental_dataset():

    print("\n========== STEP 1: EXPERIMENTAL DATASET ==========")

    base = pd.read_parquet(BASE_PATH)
    proposals = pd.read_csv(PROPOSAL_PATH)

    # Load standardized records to resolve canonical identifiers.
    candidate = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    candidate["Date"] = pd.to_datetime(
        candidate["Date"]
    ).dt.to_period("M").dt.to_timestamp()

    candidate["Record_ID"] = (
        candidate["Record_ID"].astype(str).str.strip()
    )

    proposals["Record_ID"] = (
         proposals["Record_ID"].astype(str).str.strip()
    )

    if candidate["Record_ID"].duplicated().any():
        raise ValueError("Duplicate Record_ID values in standardized candidate.")

    base["Date"] = pd.to_datetime(base["Date"]).dt.to_period(
        "M"
    ).dt.to_timestamp()

    proposals["Date"] = pd.to_datetime(
        proposals["Date"],
        format="mixed",
        dayfirst=False,
        errors="raise",
    ).dt.to_period("M").dt.to_timestamp()

    # Normalize proposal region labels to match modeling-base categories.
    region_map = {
        "asia pacific": "Asia Pacific",
        "apac": "Asia Pacific",
        "india": "India",
        "latin america": "Latin America",
        "north america": "North America",
    }

    proposals["Region"] = (
        proposals["Region"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(region_map)
        .fillna(proposals["Region"].astype(str).str.strip())
    )

        # Resolve canonical Date, SKU_ID and Region using Record_ID.
    candidate_lookup = candidate.set_index("Record_ID")

    canonical_date = proposals["Record_ID"].map(
        candidate_lookup["Date"]
    )

    canonical_sku = proposals["Record_ID"].map(
        candidate_lookup["SKU_ID"]
    )

    canonical_region = proposals["Record_ID"].map(
        candidate_lookup["Region"]
    )

    canonical_units = proposals["Record_ID"].map(
        candidate_lookup["Units_Sold"]
    )

    if (
        canonical_date.isna().any()
        or canonical_sku.isna().any()
        or canonical_region.isna().any()
    ):
        raise ValueError(
            "Some proposal Record_ID values are missing from "
            "the standardized candidate dataset."
        )

    # Verify the proposal's original quantity against its source record.
    proposal_original = pd.to_numeric(
        proposals["Original_Units_Sold"],
        errors="coerce",
    )

    canonical_units = pd.to_numeric(
        canonical_units,
        errors="coerce",
    )

    if not np.isclose(
        proposal_original.to_numpy(dtype=float),
        canonical_units.to_numpy(dtype=float),
        equal_nan=False,
    ).all():
        raise ValueError(
            "Proposal original quantities do not match standardized records."
        )

    # Replace noncanonical proposal keys with authoritative keys.
    proposals["Date"] = pd.to_datetime(canonical_date).dt.to_period(
        "M"
    ).dt.to_timestamp()

    proposals["SKU_ID"] = canonical_sku.to_numpy()
    proposals["Region"] = canonical_region.to_numpy()

    print("Canonical Record_ID matches:", len(proposals))
    print("Canonical SKU/region/date resolution: PASS")

    proposals["Original_Units_Sold"] = pd.to_numeric(
        proposals["Original_Units_Sold"],
        errors="coerce",
    )

    proposals["Proposed_Units_Sold"] = pd.to_numeric(
        proposals["Proposed_Units_Sold"],
        errors="coerce",
    )

    print("Original modeling rows:", len(base))
    print("Proposal rows:", len(proposals))

    if proposals.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate proposal monthly SKU-region keys."
        )

    if base.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate keys in original modeling base."
        )

    if not (
        proposals["Correction_Status"]
        == "PROPOSED_NOT_APPLIED"
    ).all():
        raise ValueError(
            "Unexpected correction status in proposal file."
        )

    if not (
        proposals["Evidence_Tier"]
        == "STRONG_QUANTITY_SCALING_EVIDENCE"
    ).all():
        raise ValueError(
            "Proposal file contains candidates outside the "
            "strong evidence tier. Review before proceeding."
        )

    if proposals[
        ["Original_Units_Sold", "Proposed_Units_Sold"]
    ].isna().any().any():
        raise ValueError("Missing proposal quantities.")

    if (
        proposals["Proposed_Units_Sold"] < 0
    ).any():
        raise ValueError("Negative proposed quantities.")

    if not np.allclose(
        proposals["Proposed_Units_Sold"],
        np.round(proposals["Proposed_Units_Sold"]),
    ):
        raise ValueError("Proposed quantities are not integers.")

    # Match proposals against the original modeling base.
    proposal_columns = proposals[
        KEYS + [
            "Original_Units_Sold",
            "Proposed_Units_Sold",
            "Evidence_Tier",
        ]
    ].copy()

    merged = base.merge(
        proposal_columns,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator="_proposal_match",
    )

    matched = merged["_proposal_match"] == "both"

    if int(matched.sum()) != len(proposals):
        raise ValueError(
            "Not all proposals matched the modeling base. "
            f"Matched: {int(matched.sum())}; "
            f"Proposals: {len(proposals)}"
        )

    # Verify the original quantity before modifying anything.
    original_match = np.isclose(
        merged.loc[matched, TARGET].astype(float),
        merged.loc[matched, "Original_Units_Sold"].astype(float),
        equal_nan=False,
    )

    if not original_match.all():
        raise ValueError(
            "Original quantities do not match the modeling base."
        )

    # Apply corrections only to historical training rows.
    eligible = matched & (
        merged["Date"] <= CUTOFF_DATE
    )

    excluded_validation = matched & (
        merged["Date"] > CUTOFF_DATE
    )

    # All proposed corrections must be strictly lower.
    if not (
        merged.loc[eligible, "Proposed_Units_Sold"]
        < merged.loc[eligible, TARGET]
    ).all():
        raise ValueError(
            "At least one proposed correction is not lower "
            "than the original quantity."
        )

    corrected_count = int(eligible.sum())
    excluded_count = int(excluded_validation.sum())

    original_sum = float(
        merged.loc[eligible, TARGET].sum()
    )

    proposed_sum = float(
        merged.loc[eligible, "Proposed_Units_Sold"].sum()
    )

    merged.loc[eligible, TARGET] = (
        merged.loc[eligible, "Proposed_Units_Sold"]
    )

    experimental = merged[base.columns].copy()

    # Preserve the original row count and monthly grain.
    if len(experimental) != len(base):
        raise ValueError("Experimental row count changed.")

    if experimental.duplicated(KEYS).any():
        raise ValueError("Experimental dataset has duplicate keys.")

    # Confirm that no validation-period target was modified.
    validation_mask = (
        experimental["Date"].between(
            VALIDATION_START,
            VALIDATION_END,
        )
    )

    original_validation = base.loc[
        validation_mask, TARGET
    ].to_numpy(dtype=float)

    experimental_validation = experimental.loc[
        validation_mask, TARGET
    ].to_numpy(dtype=float)

    if not np.array_equal(
        original_validation,
        experimental_validation,
    ):
        raise ValueError(
            "Validation actuals changed unexpectedly."
        )

    experimental.to_parquet(
        EXPERIMENTAL_BASE_PATH,
        index=False,
    )

    audit = {
        "experiment": EXPERIMENT_NAME,
        "proposal_rows": int(len(proposals)),
        "matched_proposals": int(matched.sum()),
        "historical_corrections_applied": corrected_count,
        "validation_or_future_proposals_excluded": excluded_count,
        "training_cutoff": str(CUTOFF_DATE.date()),
        "original_corrected_quantity_sum": original_sum,
        "experimental_corrected_quantity_sum": proposed_sum,
        "quantity_reduction": original_sum - proposed_sum,
        "original_modeling_rows": int(len(base)),
        "experimental_modeling_rows": int(len(experimental)),
        "validation_actuals_unchanged": True,
        "corrections_applied_to_original_dataset": False,
    }

    with open(AUDIT_PATH, "w", encoding="utf-8") as file:
        json.dump(audit, file, indent=4)

    print("\nCorrection audit:")
    print(json.dumps(audit, indent=4))

    print("\nSaved:", EXPERIMENTAL_BASE_PATH)

    return experimental


# ============================================================
# STEP 2: REBUILD DEMAND LAG FEATURES
# ============================================================

def build_experimental_features(experimental):

    print("\n========== STEP 2: REBUILD DEMAND FEATURES ==========")

    test = pd.read_parquet(TEST_PATH)

    train_features, test_features = build_calendar_lags(
        experimental,
        test,
    )

    if train_features.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate keys after experimental lag building."
        )

    if len(train_features) != len(experimental):
        raise ValueError(
            "Experimental lag-building row count mismatch."
        )

    if (
        set(train_features.columns) - {TARGET}
        != set(test_features.columns)
    ):
        raise ValueError(
            "Experimental train/test feature mismatch."
        )

    train_features.to_parquet(
        EXPERIMENTAL_FEATURE_PATH,
        index=False,
    )

    print("Experimental feature rows:", len(train_features))
    print(
        "Demand features:",
        sum(
            c.startswith("demand_")
            or c in ["month_sin", "month_cos", "year_index"]
            for c in train_features.columns
        ),
    )

    print("Saved:", EXPERIMENTAL_FEATURE_PATH)

    return train_features


# ============================================================
# STEP 3: TRAIN EXPERIMENTAL XGBOOST
# ============================================================

def train_experimental_model(df):

    print("\n========== STEP 3: TRAIN EXPERIMENTAL MODEL ==========")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    training = df[
        df["Date"] <= CUTOFF_DATE
    ].copy()

    if training[TARGET].isna().any():
        raise ValueError("Missing experimental training targets.")

    X_train, feature_columns, category_levels = (
        prepare_features(training)
    )

    y_train = training[TARGET].astype(float)

    print("Training rows:", len(training))
    print("Feature count:", len(feature_columns))
    print("XGBoost version:", xgb.__version__)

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

        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining experimental model...")

    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    model.save_model(str(MODEL_PATH))

    metadata = {
        "model_type": "XGBRegressor",
        "experiment": EXPERIMENT_NAME,
        "xgboost_version": xgb.__version__,
        "training_cutoff": str(CUTOFF_DATE.date()),
        "training_rows": int(len(training)),
        "target": TARGET,
        "feature_columns": feature_columns,
        "categorical_columns": [
            c for c in [
                "SKU_ID",
                "Region",
                "Product_Family",
                "Business_Unit",
                "Customer_Name",
                "Sales_Channel",
                "Size_Class",
                "Powertrain_Application",
                "Replaces_SKU",
                "Lifecycle_Status",
            ]
            if c in feature_columns
        ],
        "category_levels": category_levels,
        "parameters": model.get_params(),
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4, default=str)

    print("Experimental model saved:", MODEL_PATH)
    print("Experimental metadata saved:", METADATA_PATH)

    return model, metadata


# ============================================================
# STEP 4: RECURSIVE BACKTEST
# ============================================================

def run_experimental_backtest(df, model, metadata):

    print("\n========== STEP 4: RECURSIVE BACKTEST ==========")

    df = df.copy()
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
        raise ValueError("Validation dataset is empty.")

    if validation[TARGET].isna().any():
        raise ValueError("Validation actuals contain missing values.")

    # Confirm the validation actuals match the baseline dataset.
    baseline = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    baseline["Date"] = pd.to_datetime(baseline["Date"])

    baseline_validation = baseline[
        baseline["Date"].between(
            VALIDATION_START,
            VALIDATION_END,
        )
    ][KEYS + [TARGET]].copy()

    check = validation[KEYS + [TARGET]].merge(
        baseline_validation,
        on=KEYS,
        how="inner",
        suffixes=("_experimental", "_baseline"),
        validate="one_to_one",
    )

    if len(check) != len(validation):
        raise ValueError(
            "Experimental validation keys do not match baseline."
        )

    if not np.array_equal(
        check[f"{TARGET}_experimental"].to_numpy(dtype=float),
        check[f"{TARGET}_baseline"].to_numpy(dtype=float),
    ):
        raise ValueError(
            "Validation actuals differ from the baseline."
        )

    model_path = MODEL_PATH

    loaded_model = xgb.XGBRegressor()
    loaded_model.load_model(str(model_path))

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    # Initialize history using corrected historical values only.
    history_by_pair = {}

    for (sku, region), group in historical.groupby(
        ["SKU_ID", "Region"],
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

        demand_columns = [
            c for c in dynamic_df.columns
            if c.startswith("demand_")
            or c in ["month_sin", "month_cos", "year_index"]
        ]

        for column in demand_columns:
            month_rows[column] = dynamic_df[column]

        X_month, _, _ = prepare_features(
            month_rows,
            feature_columns=feature_columns,
            category_levels=category_levels,
        )

        raw_predictions = loaded_model.predict(X_month)

        predictions = np.maximum(raw_predictions, 0)

        month_rows["Forecast_Raw"] = raw_predictions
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
                    "Forecast_Raw",
                    "Forecast",
                    "Pair_Type",
                ]
            ].copy()
        )

        # Append predictions, never validation actuals.
        for row, prediction in zip(
            month_rows.itertuples(),
            predictions,
        ):
            pair = (row.SKU_ID, row.Region)

            if pair not in history_by_pair:
                history_by_pair[pair] = {}

            history_by_pair[pair][month] = float(prediction)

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

    results = results.sort_values(
        ["Date", "SKU_ID", "Region"]
    ).reset_index(drop=True)

    if results.duplicated(KEYS).any():
        raise ValueError("Duplicate recursive prediction keys.")

    overall = calculate_metrics(
        results[TARGET],
        results["Forecast"],
    )

    overall_raw = calculate_metrics(
        results[TARGET],
        results["Forecast_Raw"],
    )

    segment_metrics = {}

    for segment in ["ESTABLISHED", "COLD_START"]:

        subset = results[
            results["Pair_Type"] == segment
        ]

        segment_metrics[segment] = calculate_metrics(
            subset[TARGET],
            subset["Forecast"],
        )

    sku_metrics = {}

    for sku, group in results.groupby("SKU_ID"):
        sku_metrics[sku] = calculate_metrics(
            group[TARGET],
            group["Forecast"],
        )

    results.to_csv(
        PREDICTION_PATH,
        index=False,
    )

    report = {
        "experiment": EXPERIMENT_NAME,
        "training_cutoff": str(CUTOFF_DATE.date()),
        "validation_start": str(VALIDATION_START.date()),
        "validation_end": str(VALIDATION_END.date()),
        "recursive_forecasting": True,
        "validation_actuals_match_baseline": True,
        "validation_rows": len(results),
        "overall_clipped": overall,
        "overall_raw": overall_raw,
        "segment_metrics": segment_metrics,
        "sku_metrics": sku_metrics,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nExperimental overall metrics:")
    print(json.dumps(overall, indent=4))

    print("\nExperimental segment metrics:")
    print(json.dumps(segment_metrics, indent=4))

    print("\nSaved predictions:", PREDICTION_PATH)
    print("Saved metrics:", METRICS_PATH)

    return report


# ============================================================
# STEP 5: COMPARE WITH BASELINE
# ============================================================

def compare_with_baseline(experimental_report):

    print("\n========== STEP 5: BASELINE COMPARISON ==========")

    baseline_path = (
        REPORTS / "global_xgb_recursive_backtest_metrics.json"
    )

    with open(
        baseline_path,
        encoding="utf-8",
    ) as file:
        baseline = json.load(file)

    baseline_metrics = baseline["overall_clipped"]
    experimental_metrics = experimental_report["overall_clipped"]

    comparison = {
        "metric": [
            "MAE",
            "RMSE",
            "WAPE_pct",
            "Bias",
            "Bias_pct",
        ],
        "baseline": [],
        "experimental": [],
        "change_experimental_minus_baseline": [],
    }

    for metric in comparison["metric"]:

        base_value = baseline_metrics.get(metric)
        exp_value = experimental_metrics.get(metric)

        comparison["baseline"].append(base_value)
        comparison["experimental"].append(exp_value)

        if base_value is not None and exp_value is not None:
            comparison["change_experimental_minus_baseline"].append(
                exp_value - base_value
            )
        else:
            comparison["change_experimental_minus_baseline"].append(
                None
            )

    comparison_df = pd.DataFrame(comparison)

    print(comparison_df.to_string(index=False))

    comparison_path = (
        REPORTS / "experimental_10x_vs_baseline_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    print("\nSaved comparison:", comparison_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("CELERIS: EXPERIMENTAL 10X CORRECTION BACKTEST")
    print("=" * 65)

    experimental = create_experimental_dataset()

    features = build_experimental_features(experimental)

    model, metadata = train_experimental_model(features)

    report = run_experimental_backtest(
        features,
        model,
        metadata,
    )

    compare_with_baseline(report)

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nOriginal baseline datasets and models were preserved.")
    print("No original cleaned quantities were modified.")


if __name__ == "__main__":
    main()
