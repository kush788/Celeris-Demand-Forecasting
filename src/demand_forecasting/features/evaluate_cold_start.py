
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports"

AS_OF_DATE = pd.Timestamp("2025-10-01")
VALIDATION_END = pd.Timestamp("2026-10-01")
MIN_COMPARABLE_SKUS = 5

TARGET_SKUS = {
    "BSS-012": {
        "family": "Brake & Safety Systems",
        "size": "Standard 25",
        "powertrain": "Universal",
    },
    "ELA-017": {
        "family": "Electrical Assemblies",
        "size": "Large 45",
        "powertrain": "EV",
    },
    "PMP-019": {
        "family": "Precision Machined Parts",
        "size": "Industrial 100",
        "powertrain": "EV",
    },
    "THM-011": {
        "family": "Thermal Management",
        "size": "Compact 12",
        "powertrain": "EV",
    },
}


def calculate_launch_age(df):
    """Calculate launch age in calendar months."""
    return (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )


def calculate_metrics(group):
    """Calculate forecast evaluation metrics."""
    actual = group["Units_Sold"].astype(float).to_numpy()
    predicted = group["Units_Sold_Forecast"].astype(float).to_numpy()

    absolute_error = np.abs(actual - predicted)
    denominator = np.abs(actual).sum()

    return {
        "rows": int(len(group)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "WAPE_pct": (
            float(absolute_error.sum() / denominator * 100)
            if denominator > 0
            else None
        ),
        "Bias": float((predicted - actual).sum()),
        "Bias_pct": (
            float((predicted - actual).sum() / denominator * 100)
            if denominator > 0
            else None
        ),
    }


def get_sku_age_values(cohort, age, region=None):
    """
    Return one median value per comparable SKU at a given launch age.

    For regional cohorts, each SKU contributes one median for that region.
    For cross-region cohorts, each SKU contributes one median across its
    available regions.
    """
    selected = cohort[
        cohort["months_since_launch"] == age
    ].copy()

    if region is not None:
        selected = selected[selected["Region"] == region]

    if selected.empty:
        return pd.Series(dtype=float)

    return (
        selected.groupby("SKU_ID", observed=True)["Units_Sold"]
        .median()
        .dropna()
    )


def select_launch_ramp(
    history,
    attrs,
    region,
    age,
):
    """
    Select a launch-age estimate using the hierarchical cohort.

    Each level must contain at least MIN_COMPARABLE_SKUS distinct SKUs.
    """
    family = history[
        (history["Product_Family"] == attrs["family"])
    ].copy()

    exact = family[
        (family["Size_Class"] == attrs["size"])
        & (
            family["Powertrain_Application"]
            == attrs["powertrain"]
        )
    ].copy()

    same_powertrain = family[
        family["Powertrain_Application"]
        == attrs["powertrain"]
    ].copy()

    candidates = [
        (
            "EXACT_SIZE_POWERTRAIN_REGION",
            exact,
            region,
        ),
        (
            "SAME_POWERTRAIN_REGION",
            same_powertrain,
            region,
        ),
        (
            "SAME_FAMILY_REGION",
            family,
            region,
        ),
        (
            "SAME_POWERTRAIN_ALL_REGIONS",
            same_powertrain,
            None,
        ),
        (
            "SAME_FAMILY_ALL_REGIONS",
            family,
            None,
        ),
    ]

    for cohort_name, cohort, selected_region in candidates:
        sku_values = get_sku_age_values(
            cohort=cohort,
            age=age,
            region=selected_region,
        )

        sku_count = int(sku_values.size)

        if sku_count >= MIN_COMPARABLE_SKUS:
            return {
                "forecast": float(sku_values.median()),
                "cohort": cohort_name,
                "comparable_sku_count": sku_count,
                "status": "PREDICTED",
            }

    return {
        "forecast": np.nan,
        "cohort": "NO_ELIGIBLE_COHORT",
        "comparable_sku_count": 0,
        "status": "NO_PREDICTION",
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_path = DATA_DIR / "train_modeling_base.parquet"

    print("=" * 85)
    print("COLD-START LAUNCH-RAMP VALIDATION")
    print("=" * 85)

    df = pd.read_parquet(input_path)

    required_columns = [
        "Date",
        "SKU_ID",
        "Region",
        "Product_Family",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
        "Units_Sold",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])
    df["Units_Sold"] = pd.to_numeric(
        df["Units_Sold"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Date",
            "SKU_ID",
            "Region",
            "Launch_Date",
            "Units_Sold",
        ]
    ).copy()

    # ---------------------------------------------------------
    # 1. Build historical comparable-SKU data.
    #    Nothing after the backtest origin is allowed here.
    # ---------------------------------------------------------
    history = df[
        (df["Date"] <= AS_OF_DATE)
        & (df["Launch_Date"] <= AS_OF_DATE)
    ].copy()

    history["months_since_launch"] = calculate_launch_age(history)

    history = history[
        history["months_since_launch"] >= 0
    ].copy()

    # Target SKUs must never contribute to their own benchmark.
    history = history[
        ~history["SKU_ID"].isin(TARGET_SKUS.keys())
    ].copy()

    print(f"\nHistorical cutoff: {AS_OF_DATE.date()}")
    print(f"Historical rows: {len(history):,}")
    print(f"Historical comparable SKUs: {history['SKU_ID'].nunique():,}")

    
    # ---------------------------------------------------------
    # 2. Select only genuinely unseen SKU-Region combinations.
    # ---------------------------------------------------------

    # Identify SKU-Region combinations with any observations
    # available on or before the backtest origin.
    observed_pairs = (
        df[df["Date"] <= AS_OF_DATE][
            ["SKU_ID", "Region"]
        ]
        .drop_duplicates()
    )

    observed_pairs["historically_observed"] = True

    # Start with all validation-period observations for target SKUs.
    validation_candidates = df[
        df["SKU_ID"].isin(TARGET_SKUS.keys())
        & (df["Date"] > AS_OF_DATE)
        & (df["Date"] <= VALIDATION_END)
    ].copy()

    # Remove SKU-Region combinations that already existed
    # before or on the backtest origin.
    validation = validation_candidates.merge(
        observed_pairs,
        on=["SKU_ID", "Region"],
        how="left",
    )

    validation = validation[
        validation["historically_observed"].isna()
    ].copy()

    validation = validation.drop(
        columns=["historically_observed"]
    )

    validation["months_since_launch"] = calculate_launch_age(
        validation
    )

    validation = validation[
        validation["months_since_launch"] >= 0
    ].copy()

    validation = validation.sort_values(
        ["SKU_ID", "Region", "Date"]
    ).reset_index(drop=True)

    print(
        f"\nAll target-SKU validation rows: "
        f"{len(validation_candidates):,}"
    )
    print(
        f"Historically unseen SKU-Region validation rows: "
        f"{len(validation):,}"
    )

    print("\nUnseen SKU-Region combinations:")
    print(
        validation[["SKU_ID", "Region"]]
        .drop_duplicates()
        .sort_values(["SKU_ID", "Region"])
        .to_string(index=False)
    )

    actual_skus = set(validation["SKU_ID"].unique())
    expected_skus = set(TARGET_SKUS.keys())

    if actual_skus != expected_skus:
        raise RuntimeError(
            "Unexpected validation SKU set. "
            f"Expected {sorted(expected_skus)}, "
            f"found {sorted(actual_skus)}"
        )

    if len(validation) != 96:
        raise RuntimeError(
            f"Expected 96 post-launch validation rows, found {len(validation)}. "
            "Inspect the unseen SKU-Region combinations above."
        )

    print("\nValidation rows by SKU:")
    print(validation.groupby("SKU_ID").size().to_string())

    print("\nValidation rows by launch age:")
    print(
        validation.groupby("months_since_launch")
        .size()
        .sort_index()
        .to_string()
    )


    # ---------------------------------------------------------
    # 3. Predict each validation row independently.
    # ---------------------------------------------------------
    prediction_rows = []

    for _, row in validation.iterrows():
        sku = row["SKU_ID"]
        attrs = TARGET_SKUS[sku]

        age = int(row["months_since_launch"])
        region = row["Region"]

        selected = select_launch_ramp(
            history=history,
            attrs=attrs,
            region=region,
            age=age,
        )

        raw_forecast = selected["forecast"]

        # Sales demand forecasts cannot be negative.
        forecast = (
            max(0.0, raw_forecast)
            if pd.notna(raw_forecast)
            else np.nan
        )

        prediction_rows.append(
            {
                "Date": row["Date"],
                "SKU_ID": sku,
                "Region": region,
                "Launch_Date": row["Launch_Date"],
                "Months_Since_Launch": age,
                "Units_Sold": float(row["Units_Sold"]),
                "Raw_Forecast": raw_forecast,
                "Units_Sold_Forecast": forecast,
                "Selected_Cohort": selected["cohort"],
                "Comparable_SKU_Count": selected[
                    "comparable_sku_count"
                ],
                "Prediction_Status": selected["status"],
            }
        )

    predictions = pd.DataFrame(prediction_rows)

    # ---------------------------------------------------------
    # 4. Validate prediction completeness.
    # ---------------------------------------------------------
    no_prediction = predictions[
        predictions["Prediction_Status"] != "PREDICTED"
    ]

    if not no_prediction.empty:
        print("\nWARNING: Some rows have no eligible cohort:")
        print(
            no_prediction[
                [
                    "SKU_ID",
                    "Region",
                    "Months_Since_Launch",
                    "Selected_Cohort",
                    "Comparable_SKU_Count",
                ]
            ].to_string(index=False)
        )

    evaluated = predictions.dropna(
        subset=["Units_Sold_Forecast"]
    ).copy()

    if evaluated.empty:
        raise RuntimeError(
            "No validation rows received a prediction."
        )

    # ---------------------------------------------------------
    # 5. Calculate overall and per-SKU metrics.
    # ---------------------------------------------------------
    overall_metrics = calculate_metrics(evaluated)

    sku_metrics = {}

    for sku, group in evaluated.groupby("SKU_ID"):
        sku_metrics[sku] = calculate_metrics(group)

    # ---------------------------------------------------------
    # 6. Save outputs.
    # ---------------------------------------------------------
    prediction_path = (
        OUTPUT_DIR / "cold_start_validation_predictions.csv"
    )

    metrics_path = (
        OUTPUT_DIR / "cold_start_validation_metrics.json"
    )

    cohort_path = (
        OUTPUT_DIR / "cold_start_validation_cohort_summary.csv"
    )

    predictions.to_csv(prediction_path, index=False)

    metrics_report = {
        "as_of_date": str(AS_OF_DATE.date()),
        "validation_end": str(VALIDATION_END.date()),
        "minimum_comparable_skus": MIN_COMPARABLE_SKUS,
        "validation_rows": int(len(validation)),
        "predicted_rows": int(len(evaluated)),
        "rows_without_prediction": int(len(no_prediction)),
        "overall": overall_metrics,
        "by_sku": sku_metrics,
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics_report, file, indent=4)

    cohort_summary = (
        predictions.groupby(
            [
                "SKU_ID",
                "Selected_Cohort",
                "Prediction_Status",
            ],
            dropna=False,
        )
        .agg(
            rows=("SKU_ID", "size"),
            min_comparable_skus=("Comparable_SKU_Count", "min"),
            max_comparable_skus=("Comparable_SKU_Count", "max"),
        )
        .reset_index()
    )

    cohort_summary.to_csv(cohort_path, index=False)

    # ---------------------------------------------------------
    # 7. Print results.
    # ---------------------------------------------------------
    print("\n" + "=" * 85)
    print("OVERALL COLD-START METRICS")
    print("=" * 85)

    for metric, value in overall_metrics.items():
        print(f"{metric}: {value}")

    print("\n" + "=" * 85)
    print("METRICS BY SKU")
    print("=" * 85)

    for sku, metrics in sku_metrics.items():
        print(f"\n{sku}")

        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print("\n" + "=" * 85)
    print("COHORT SELECTION SUMMARY")
    print("=" * 85)

    print(cohort_summary.to_string(index=False))

    print("\n" + "=" * 85)
    print("SAMPLE ROW-LEVEL PREDICTIONS")
    print("=" * 85)

    print(
        predictions[
            [
                "Date",
                "SKU_ID",
                "Region",
                "Months_Since_Launch",
                "Units_Sold",
                "Units_Sold_Forecast",
                "Selected_Cohort",
                "Comparable_SKU_Count",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("COLD-START VALIDATION COMPLETED")
    print(f"Predictions: {prediction_path}")
    print(f"Metrics:     {metrics_path}")
    print(f"Cohorts:     {cohort_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
