import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.features.build_demand_lags import build_calendar_lags
from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.models.backtest import calculate_metrics, get_demand_features
from demand_forecasting.utils.paths import DATA_PROCESSED, MODELS, REPORTS


# ============================================================
# CONFIGURATION
# ============================================================

CUTOFF_DATE = pd.Timestamp("2025-10-01")
VALIDATION_START = pd.Timestamp("2025-11-01")
VALIDATION_END = pd.Timestamp("2026-10-01")

TARGET = "Units_Sold"
KEYS = ["Date", "SKU_ID", "Region"]

RECORD_ID = "CEL-0015030"
ORIGINAL_UNITS = 6700.0
CORRECTED_UNITS = 67.0

EXPERIMENT_NAME = "bss036_single_record_100x"

BASE_PATH = DATA_PROCESSED / "train_modeling_base.parquet"
TEST_PATH = DATA_PROCESSED / "test_modeling_base.parquet"

EXPERIMENTAL_BASE_PATH = (
    DATA_PROCESSED / "train_modeling_base_bss036_experimental.parquet"
)
EXPERIMENTAL_FEATURE_PATH = (
    DATA_PROCESSED / "train_demand_features_bss036_experimental.parquet"
)

MODEL_PATH = MODELS / "global_xgb_bss036_experimental.json"
METADATA_PATH = REPORTS / "global_xgb_bss036_experimental_metadata.json"
PREDICTION_PATH = REPORTS / "global_xgb_recursive_backtest_bss036_experimental.csv"
METRICS_PATH = REPORTS / "global_xgb_recursive_backtest_bss036_experimental_metrics.json"
AUDIT_PATH = REPORTS / "bss036_single_record_experiment_audit.json"
COMPARISON_PATH = REPORTS / "bss036_experiment_comparison.csv"


# ============================================================
# STEP 1: CREATE SEPARATE EXPERIMENTAL DATASET
# ============================================================

def create_experimental_dataset():

    print("\n========== STEP 1: EXPERIMENTAL DATASET ==========")

    base = pd.read_parquet(BASE_PATH)
    base["Date"] = pd.to_datetime(base["Date"]).dt.to_period("M").dt.to_timestamp()

    candidate = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )
    candidate["Record_ID"] = candidate["Record_ID"].astype(str).str.strip()

    if candidate["Record_ID"].duplicated().any():
        raise ValueError("Duplicate Record_ID values in candidate dataset.")

    source = candidate[
        candidate["Record_ID"] == RECORD_ID
    ]

    if len(source) != 1:
        raise ValueError(
            f"Expected exactly one source record; found {len(source)}."
        )

    source_row = source.iloc[0]

    source_date = pd.Timestamp(source_row["Date"]).to_period("M").to_timestamp()
    source_sku = str(source_row["SKU_ID"]).strip()
    source_region = str(source_row["Region"]).strip()
    source_units = float(source_row["Units_Sold"])

    if source_date > CUTOFF_DATE:
        raise ValueError("Target record is outside the historical training period.")

    if not np.isclose(source_units, ORIGINAL_UNITS):
        raise ValueError(
            f"Source quantity mismatch: expected {ORIGINAL_UNITS}, got {source_units}."
        )

    mask = (
        (base["Date"] == source_date)
        & (base["SKU_ID"].astype(str).str.strip() == source_sku)
        & (base["Region"].astype(str).str.strip() == source_region)
    )

    if int(mask.sum()) != 1:
        raise ValueError(
            f"Expected one modeling-base match; found {int(mask.sum())}."
        )

    if not np.isclose(float(base.loc[mask, TARGET].iloc[0]), ORIGINAL_UNITS):
        raise ValueError("Modeling-base quantity does not match expected original.")

    experimental = base.copy()
    experimental.loc[mask, TARGET] = CORRECTED_UNITS

    if not np.isclose(float(experimental.loc[mask, TARGET].iloc[0]), CORRECTED_UNITS):
        raise ValueError("Experimental correction was not applied correctly.")

    # Verify that this is the only changed target value.
    changed = ~np.isclose(
        base[TARGET].to_numpy(dtype=float),
        experimental[TARGET].to_numpy(dtype=float),
        equal_nan=True,
    )

    if int(changed.sum()) != 1:
        raise ValueError(f"Expected exactly one changed row; found {int(changed.sum())}.")

    # Confirm validation actuals are unchanged.
    validation_mask = base["Date"].between(VALIDATION_START, VALIDATION_END)

    if not np.array_equal(
        base.loc[validation_mask, TARGET].to_numpy(dtype=float),
        experimental.loc[validation_mask, TARGET].to_numpy(dtype=float),
    ):
        raise ValueError("Validation actuals changed.")

    experimental.to_parquet(EXPERIMENTAL_BASE_PATH, index=False)

    audit = {
        "experiment": EXPERIMENT_NAME,
        "record_id": RECORD_ID,
        "date": str(source_date.date()),
        "sku_id": source_sku,
        "region": source_region,
        "original_units": ORIGINAL_UNITS,
        "experimental_units": CORRECTED_UNITS,
        "quantity_reduction": ORIGINAL_UNITS - CORRECTED_UNITS,
        "changed_rows": int(changed.sum()),
        "original_rows": len(base),
        "experimental_rows": len(experimental),
        "validation_actuals_unchanged": True,
        "original_dataset_modified": False,
    }

    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=4)

    print(json.dumps(audit, indent=4))
    print("Saved:", EXPERIMENTAL_BASE_PATH)

    return experimental


# ============================================================
# STEP 2: REBUILD FEATURES
# ============================================================

def build_experimental_features(experimental):

    print("\n========== STEP 2: REBUILD FEATURES ==========")

    test = pd.read_parquet(TEST_PATH)

    train_features, test_features = build_calendar_lags(
        experimental,
        test,
    )

    if len(train_features) != len(experimental):
        raise ValueError("Experimental feature row count mismatch.")

    if train_features.duplicated(KEYS).any():
        raise ValueError("Duplicate keys in experimental features.")

    if set(train_features.columns) - {TARGET} != set(test_features.columns):
        raise ValueError("Train/test feature mismatch.")

    train_features.to_parquet(EXPERIMENTAL_FEATURE_PATH, index=False)

    # Verify the October record and November lag directly.
    check = train_features[
        (train_features["SKU_ID"] == "BSS-036")
        & (train_features["Region"] == "Asia Pacific")
        & (train_features["Date"].isin([
            pd.Timestamp("2025-10-01"),
            pd.Timestamp("2025-11-01"),
        ]))
    ][[
        "Date", TARGET, "demand_lag_1",
        "demand_rolling_mean_3", "demand_rolling_mean_6"
    ]]

    print("\nBSS-036 lag verification:")
    print(check.to_string(index=False))

    november = check[check["Date"] == pd.Timestamp("2025-11-01")]

    if len(november) != 1 or not np.isclose(
        float(november["demand_lag_1"].iloc[0]),
        CORRECTED_UNITS,
    ):
        raise ValueError("November lag_1 does not reflect corrected October demand.")

    print("\nSaved:", EXPERIMENTAL_FEATURE_PATH)

    return train_features


# ============================================================
# STEP 3: TRAIN MODEL
# ============================================================

def train_experimental_model(df):

    print("\n========== STEP 3: TRAIN EXPERIMENTAL MODEL ==========")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    training = df[df["Date"] <= CUTOFF_DATE].copy()

    X_train, feature_columns, category_levels = prepare_features(training)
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
        random_state=42,
        n_jobs=-1,
    )

    print("Training rows:", len(training))
    print("Feature count:", len(feature_columns))
    print("Training model...")

    model.fit(X_train, y_train, verbose=False)
    model.save_model(str(MODEL_PATH))

    metadata = {
        "model_type": "XGBRegressor",
        "experiment": EXPERIMENT_NAME,
        "xgboost_version": xgb.__version__,
        "training_cutoff": str(CUTOFF_DATE.date()),
        "training_rows": len(training),
        "target": TARGET,
        "feature_columns": feature_columns,
        "category_levels": category_levels,
        "parameters": model.get_params(),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, default=str)

    print("Saved model:", MODEL_PATH)
    print("Saved metadata:", METADATA_PATH)

    return model, metadata


# ============================================================
# STEP 4: RECURSIVE BACKTEST
# ============================================================

def run_experimental_backtest(df, model, metadata):

    print("\n========== STEP 4: RECURSIVE BACKTEST ==========")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    historical = df[df["Date"] <= CUTOFF_DATE].copy()
    validation = df[
        df["Date"].between(VALIDATION_START, VALIDATION_END)
    ].copy()

    baseline = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )
    baseline["Date"] = pd.to_datetime(baseline["Date"])

    baseline_validation = baseline[
        baseline["Date"].between(VALIDATION_START, VALIDATION_END)
    ][KEYS + [TARGET]]

    check = validation[KEYS + [TARGET]].merge(
        baseline_validation,
        on=KEYS,
        how="inner",
        suffixes=("_experiment", "_baseline"),
        validate="one_to_one",
    )

    if len(check) != len(validation):
        raise ValueError("Validation keys do not match baseline.")

    if not np.array_equal(
        check[f"{TARGET}_experiment"].to_numpy(dtype=float),
        check[f"{TARGET}_baseline"].to_numpy(dtype=float),
    ):
        raise ValueError("Validation actuals differ from baseline.")

    loaded_model = xgb.XGBRegressor()
    loaded_model.load_model(str(MODEL_PATH))

    feature_columns = metadata["feature_columns"]
    category_levels = metadata["category_levels"]

    history_by_pair = {}

    for (sku, region), group in historical.groupby(
        ["SKU_ID", "Region"], sort=False
    ):
        history_by_pair[(sku, region)] = {
            row.Date: float(row.Units_Sold)
            for row in group.itertuples()
        }

    train_pairs = set(history_by_pair)
    global_start = historical["Date"].min()
    prediction_frames = []

    for month in sorted(validation["Date"].unique()):

        month = pd.Timestamp(month)
        month_rows = validation[validation["Date"] == month].copy()

        dynamic_features = []

        for row in month_rows.itertuples():
            history = history_by_pair.get((row.SKU_ID, row.Region), {})
            dynamic_features.append(
                get_demand_features(history, month, global_start)
            )

        dynamic_df = pd.DataFrame(dynamic_features, index=month_rows.index)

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

        raw = loaded_model.predict(X_month)
        predictions = np.maximum(raw, 0)

        month_rows["Forecast_Raw"] = raw
        month_rows["Forecast"] = predictions
        month_rows["Pair_Type"] = [
            "ESTABLISHED" if (r.SKU_ID, r.Region) in train_pairs else "COLD_START"
            for r in month_rows.itertuples()
        ]

        prediction_frames.append(
            month_rows[
                KEYS + [TARGET, "Forecast_Raw", "Forecast", "Pair_Type"]
            ].copy()
        )

        # Use predictions, never validation actuals, in recursive history.
        for row, prediction in zip(month_rows.itertuples(), predictions):
            pair = (row.SKU_ID, row.Region)
            history_by_pair.setdefault(pair, {})[month] = float(prediction)

        print(month.strftime("%Y-%m"), "| rows:", len(month_rows))

    results = pd.concat(prediction_frames, ignore_index=True)
    results = results.sort_values(KEYS).reset_index(drop=True)

    overall = calculate_metrics(results[TARGET], results["Forecast"])
    overall_raw = calculate_metrics(results[TARGET], results["Forecast_Raw"])

    segments = {}

    for segment in ["ESTABLISHED", "COLD_START"]:
        subset = results[results["Pair_Type"] == segment]
        segments[segment] = calculate_metrics(
            subset[TARGET], subset["Forecast"]
        )

    results.to_csv(PREDICTION_PATH, index=False)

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
        "segment_metrics": segments,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nExperimental overall metrics:")
    print(json.dumps(overall, indent=4))
    print("\nSegment metrics:")
    print(json.dumps(segments, indent=4))
    print("\nSaved predictions:", PREDICTION_PATH)
    print("Saved metrics:", METRICS_PATH)

    return report


# ============================================================
# STEP 5: COMPARE EXPERIMENTS
# ============================================================

def compare_experiments(report):

    print("\n========== STEP 5: EXPERIMENT COMPARISON ==========")

    baseline_path = REPORTS / "global_xgb_recursive_backtest_metrics.json"
    tenx_path = REPORTS / "global_xgb_recursive_backtest_experimental_10x_metrics.json"

    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)

    with open(tenx_path, encoding="utf-8") as f:
        tenx = json.load(f)

    sources = {
        "baseline": baseline["overall_clipped"],
        "experimental_10x": tenx["overall_clipped"],
        "bss036_single_record": report["overall_clipped"],
    }

    rows = []

    for metric in ["MAE", "RMSE", "WAPE_pct", "Bias", "Bias_pct"]:
        row = {"metric": metric}
        for name, values in sources.items():
            row[name] = values.get(metric)
        rows.append(row)

    comparison = pd.DataFrame(rows)
    print(comparison.to_string(index=False))
    comparison.to_csv(COMPARISON_PATH, index=False)

    print("\nSaved comparison:", COMPARISON_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("CELERIS: BSS-036 SINGLE-RECORD CORRECTION EXPERIMENT")
    print("=" * 65)

    experimental = create_experimental_dataset()
    features = build_experimental_features(experimental)
    model, metadata = train_experimental_model(features)

    report = run_experimental_backtest(features, model, metadata)
    compare_experiments(report)

    print("\nEXPERIMENT COMPLETED")
    print("Original baseline and 10X experiment files were preserved.")


if __name__ == "__main__":
    main()
