
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS


AS_OF_DATE = pd.Timestamp("2025-10-01")
MIN_COMPARABLE_SKUS = 5

TARGET_SKUS = ["PMP-020", "PTC-029", "THM-012"]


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


def select_cohort(history, attrs, region, age):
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

    for name, cohort, selected_region in candidates:
        sku_values = get_sku_age_values(
            cohort,
            age,
            selected_region,
        )

        count = int(sku_values.size)

        if count >= MIN_COMPARABLE_SKUS:
            return {
                "Selected_Cohort": name,
                "Comparable_SKU_Count": count,
                "Status": "COVERED",
            }

    return {
        "Selected_Cohort": "NO_ELIGIBLE_COHORT",
        "Comparable_SKU_Count": 0,
        "Status": "UNCOVERED",
    }


def main():
    print("\n========== PLANNED COLD-START COHORT AUDIT ==========")

    train_path = DATA_PROCESSED / "train_modeling_base.parquet"
    test_path = DATA_PROCESSED / "test_modeling_base.parquet"

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    for df in [train, test]:
        df["Date"] = pd.to_datetime(df["Date"])
        df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    # -----------------------------------------------------
    # 1. Build historical comparable-SKU dataset.
    # -----------------------------------------------------
    history = train[
        (train["Date"] <= AS_OF_DATE)
        & (train["Launch_Date"] <= AS_OF_DATE)
        & (~train["SKU_ID"].isin(TARGET_SKUS))
    ].copy()

    history["months_since_launch"] = calculate_launch_age(history)

    history = history[
        history["months_since_launch"] >= 0
    ].copy()

    print("\nHistorical data:")
    print("Cutoff:", AS_OF_DATE.date())
    print("Rows:", len(history))
    print("Comparable SKUs:", history["SKU_ID"].nunique())

    # -----------------------------------------------------
    # 2. Read planned SKU attributes from test data.
    # -----------------------------------------------------
    attribute_columns = [
        "Product_Family",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
    ]

    targets = test[
        test["SKU_ID"].isin(TARGET_SKUS)
    ].copy()

    if targets.empty:
        raise ValueError("No planned SKU rows found in test data.")

    attribute_counts = (
        targets.groupby("SKU_ID")[attribute_columns]
        .nunique(dropna=False)
    )

    if (attribute_counts > 1).any().any():
        raise ValueError(
            "Inconsistent planned SKU attributes found:\n"
            f"{attribute_counts}"
        )

    attributes = (
        targets[["SKU_ID"] + attribute_columns]
        .drop_duplicates("SKU_ID")
        .set_index("SKU_ID")
        .to_dict(orient="index")
    )

    if set(attributes) != set(TARGET_SKUS):
        raise ValueError(
            f"Expected {TARGET_SKUS}, found {list(attributes)}"
        )

    # -----------------------------------------------------
    # 3. Calculate launch age for each test row.
    # -----------------------------------------------------
    targets["Months_Since_Launch"] = calculate_launch_age(
        targets
    )

    if (targets["Months_Since_Launch"] < 0).any():
        raise ValueError("Pre-launch test rows found.")

    targets = targets.sort_values(
        ["SKU_ID", "Region", "Date"]
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # 4. Audit cohort coverage for every test row.
    # -----------------------------------------------------
    audit_rows = []

    for _, row in targets.iterrows():
        sku = row["SKU_ID"]
        attrs = attributes[sku]

        result = select_cohort(
            history=history,
            attrs=attrs,
            region=row["Region"],
            age=int(row["Months_Since_Launch"]),
        )

        audit_rows.append({
            "Date": row["Date"],
            "SKU_ID": sku,
            "Region": row["Region"],
            "Launch_Date": row["Launch_Date"],
            "Months_Since_Launch": int(
                row["Months_Since_Launch"]
            ),
            **result,
        })

    audit = pd.DataFrame(audit_rows)

    # -----------------------------------------------------
    # 5. Validate and save.
    # -----------------------------------------------------
    if audit.duplicated(
        ["Date", "SKU_ID", "Region"]
    ).any():
        raise ValueError("Duplicate test keys in audit.")

    uncovered = audit[
        audit["Status"] != "COVERED"
    ].copy()

    output_path = REPORTS / "planned_cold_start_cohort_audit.csv"
    audit.to_csv(output_path, index=False)

    print("\n========== COVERAGE SUMMARY ==========")
    print("Total planned rows:", len(audit))
    print("Covered rows:", int((audit["Status"] == "COVERED").sum()))
    print("Uncovered rows:", len(uncovered))

    print("\nCoverage by SKU:")
    print(
        audit.groupby("SKU_ID")["Status"]
        .value_counts()
        .unstack(fill_value=0)
        .to_string()
    )

    print("\nSelected cohort counts:")
    print(
        audit.groupby(
            ["SKU_ID", "Selected_Cohort", "Status"]
        )
        .size()
        .rename("Rows")
        .reset_index()
        .to_string(index=False)
    )

    print("\nCoverage by launch age:")
    print(
        audit.groupby(
            ["SKU_ID", "Months_Since_Launch", "Status"]
        )
        .size()
        .rename("Rows")
        .reset_index()
        .to_string(index=False)
    )

    if not uncovered.empty:
        print("\n========== UNCOVERED ROWS ==========")
        print(uncovered.to_string(index=False))

    print("\nSaved:", output_path)

    if uncovered.empty:
        print("\nSUCCESS: Every planned test row has an eligible cohort.")
    else:
        print(
            "\nWARNING: Some planned test rows have no eligible cohort. "
            "Do not generate final forecasts until these are addressed."
        )


if __name__ == "__main__":
    main()
