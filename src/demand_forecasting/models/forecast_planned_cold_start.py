
import pandas as pd
import numpy as np

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_FORECASTS,
    REPORTS,
)


AS_OF_DATE = pd.Timestamp("2025-10-01")
MIN_COMPARABLE_SKUS = 5

TARGET_SKUS = ["PMP-020", "PTC-029", "THM-012"]

KEYS = ["Date", "SKU_ID", "Region"]


def calculate_launch_age(df):
    return (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )


def get_sku_age_values(cohort, age, region=None):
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


def select_launch_ramp(history, attrs, region, age):
    family = history[
        history["Product_Family"] == attrs["Product_Family"]
    ].copy()

    exact = family[
        (family["Size_Class"] == attrs["Size_Class"])
        & (
            family["Powertrain_Application"]
            == attrs["Powertrain_Application"]
        )
    ].copy()

    same_powertrain = family[
        family["Powertrain_Application"]
        == attrs["Powertrain_Application"]
    ].copy()

    candidates = [
        ("EXACT_SIZE_POWERTRAIN_REGION", exact, region),
        ("SAME_POWERTRAIN_REGION", same_powertrain, region),
        ("SAME_FAMILY_REGION", family, region),
        ("SAME_POWERTRAIN_ALL_REGIONS", same_powertrain, None),
        ("SAME_FAMILY_ALL_REGIONS", family, None),
    ]

    for cohort_name, cohort, selected_region in candidates:
        sku_values = get_sku_age_values(
            cohort=cohort,
            age=age,
            region=selected_region,
        )

        comparable_count = int(sku_values.size)

        if comparable_count >= MIN_COMPARABLE_SKUS:
            raw_forecast = float(sku_values.median())

            return {
                "Raw_Forecast": raw_forecast,
                "Units_Sold_Forecast": max(0.0, raw_forecast),
                "Selected_Cohort": cohort_name,
                "Comparable_SKU_Count": comparable_count,
                "Prediction_Status": "PREDICTED",
            }

    return {
        "Raw_Forecast": np.nan,
        "Units_Sold_Forecast": np.nan,
        "Selected_Cohort": "NO_ELIGIBLE_COHORT",
        "Comparable_SKU_Count": 0,
        "Prediction_Status": "NO_PREDICTION",
    }


def main():
    print("\n========== PLANNED COLD-START FORECASTING ==========")

    train_path = DATA_PROCESSED / "train_modeling_base.parquet"
    test_path = DATA_PROCESSED / "test_modeling_base.parquet"
    audit_path = REPORTS / "planned_cold_start_cohort_audit.csv"

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    # --------------------------------------------------
    # 1. Normalize date and target columns.
    # --------------------------------------------------
    for df in [train, test]:
        df["Date"] = pd.to_datetime(df["Date"])
        df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    train["Units_Sold"] = pd.to_numeric(
        train["Units_Sold"], errors="coerce"
    )

    # --------------------------------------------------
    # 2. Build historical comparable-SKU data.
    # --------------------------------------------------
    history = train[
        (train["Date"] <= AS_OF_DATE)
        & (train["Launch_Date"] <= AS_OF_DATE)
        & (~train["SKU_ID"].isin(TARGET_SKUS))
    ].copy()

    history = history.dropna(
        subset=[
            "SKU_ID",
            "Region",
            "Product_Family",
            "Size_Class",
            "Powertrain_Application",
            "Launch_Date",
            "Units_Sold",
        ]
    ).copy()

    history["months_since_launch"] = calculate_launch_age(history)

    history = history[
        history["months_since_launch"] >= 0
    ].copy()

    print("Historical cutoff:", AS_OF_DATE.date())
    print("Historical rows:", len(history))
    print("Comparable SKUs:", history["SKU_ID"].nunique())

    # --------------------------------------------------
    # 3. Extract planned SKU test rows and attributes.
    # --------------------------------------------------
    planned = test[
        test["SKU_ID"].isin(TARGET_SKUS)
    ].copy()

    if planned.empty:
        raise ValueError("No planned SKU rows found in test data.")

    attribute_columns = [
        "Product_Family",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
    ]

    attribute_counts = (
        planned.groupby("SKU_ID")[attribute_columns]
        .nunique(dropna=False)
    )

    if (attribute_counts > 1).any().any():
        raise ValueError(
            "Inconsistent planned SKU attributes:\n"
            f"{attribute_counts}"
        )

    attributes = (
        planned[["SKU_ID"] + attribute_columns]
        .drop_duplicates("SKU_ID")
        .set_index("SKU_ID")
        .to_dict(orient="index")
    )

    if set(attributes) != set(TARGET_SKUS):
        raise ValueError(
            f"Expected planned SKUs {TARGET_SKUS}; "
            f"found {list(attributes)}"
        )

    planned["Months_Since_Launch"] = calculate_launch_age(planned)

    if (planned["Months_Since_Launch"] < 0).any():
        raise ValueError("Pre-launch test rows found.")

    planned = planned.sort_values(KEYS).reset_index(drop=True)

    if planned.duplicated(KEYS).any():
        raise ValueError("Duplicate planned test keys found.")

    # --------------------------------------------------
    # 4. Generate cohort-based forecasts.
    # --------------------------------------------------
    prediction_rows = []

    for _, row in planned.iterrows():
        sku = row["SKU_ID"]

        result = select_launch_ramp(
            history=history,
            attrs=attributes[sku],
            region=row["Region"],
            age=int(row["Months_Since_Launch"]),
        )

        prediction_rows.append({
            "Date": row["Date"],
            "SKU_ID": sku,
            "Region": row["Region"],
            "Launch_Date": row["Launch_Date"],
            "Months_Since_Launch": int(
                row["Months_Since_Launch"]
            ),
            **result,
        })

    predictions = pd.DataFrame(prediction_rows)

    # --------------------------------------------------
    # 5. Verify the forecast against the cohort audit.
    # --------------------------------------------------
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Required cohort audit not found: {audit_path}"
        )

    audit = pd.read_csv(audit_path)
    audit["Date"] = pd.to_datetime(audit["Date"])

    audit_check = predictions.merge(
        audit[
            KEYS + ["Selected_Cohort", "Comparable_SKU_Count", "Status"]
        ],
        on=KEYS,
        how="outer",
        suffixes=("_forecast", "_audit"),
        indicator=True,
        validate="one_to_one",
    )

    if not (audit_check["_merge"] == "both").all():
        raise ValueError("Forecast keys differ from cohort audit keys.")

    if not (
        audit_check["Selected_Cohort_forecast"]
        == audit_check["Selected_Cohort_audit"]
    ).all():
        raise ValueError("Selected cohorts differ from the audit.")

    if not (
        audit_check["Comparable_SKU_Count_forecast"]
        == audit_check["Comparable_SKU_Count_audit"]
    ).all():
        raise ValueError("Comparable SKU counts differ from the audit.")

    if not (audit_check["Status"] == "COVERED").all():
        raise ValueError("Cohort audit contains uncovered rows.")

    # --------------------------------------------------
    # 6. Validate forecast completeness.
    # --------------------------------------------------
    if len(predictions) != 117:
        raise ValueError(
            f"Expected 117 planned forecasts, got {len(predictions)}."
        )

    if predictions.duplicated(KEYS).any():
        raise ValueError("Duplicate forecast keys.")

    if predictions["Units_Sold_Forecast"].isna().any():
        raise ValueError("Missing planned SKU forecasts.")

    if (predictions["Units_Sold_Forecast"] < 0).any():
        raise ValueError("Negative final demand forecasts found.")

    if not (
        predictions["Prediction_Status"] == "PREDICTED"
    ).all():
        raise ValueError("Some planned rows were not predicted.")

    # --------------------------------------------------
    # 7. Save forecasts.
    # --------------------------------------------------
    DATA_FORECASTS.mkdir(parents=True, exist_ok=True)

    output_path = (
        DATA_FORECASTS / "planned_cold_start_forecasts.csv"
    )

    predictions.to_csv(output_path, index=False)

    # --------------------------------------------------
    # 8. Print summaries.
    # --------------------------------------------------
    print("\n========== FORECAST SUMMARY ==========")
    print("Total forecasts:", len(predictions))
    print(
        "Minimum forecast:",
        predictions["Units_Sold_Forecast"].min(),
    )
    print(
        "Maximum forecast:",
        predictions["Units_Sold_Forecast"].max(),
    )

    print("\nForecasts by SKU:")
    print(
        predictions.groupby("SKU_ID")
        .agg(
            Rows=("SKU_ID", "size"),
            Min_Forecast=("Units_Sold_Forecast", "min"),
            Mean_Forecast=("Units_Sold_Forecast", "mean"),
            Max_Forecast=("Units_Sold_Forecast", "max"),
        )
        .round(2)
        .to_string()
    )

    print("\nSelected cohorts:")
    print(
        predictions.groupby(
            ["SKU_ID", "Selected_Cohort"]
        )
        .size()
        .rename("Rows")
        .reset_index()
        .to_string(index=False)
    )

    print("\nFirst 15 predictions:")
    print(predictions.head(15).to_string(index=False))

    print("\nSaved:", output_path)
    print("Planned cold-start forecasting completed successfully.")


if __name__ == "__main__":
    main()
