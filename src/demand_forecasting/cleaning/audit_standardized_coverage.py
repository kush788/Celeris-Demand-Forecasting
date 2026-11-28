
import re
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS,
)


def sku_key(value):
    if pd.isna(value):
        return None

    match = re.fullmatch(
        r"([A-Z]+)[\s_-]*(\d+)",
        str(value).strip().upper()
    )

    if not match:
        return None

    prefix, number = match.groups()
    return f"{prefix}-{int(number):03d}"


def main():
    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    test = pd.read_csv(DATA_RAW / "test.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    # Standardize test SKU identifiers using the same master convention
    master["SKU_Key"] = master["SKU_ID"].apply(sku_key)
    sku_lookup = dict(zip(master["SKU_Key"], master["SKU_ID"]))

    test["SKU_ID"] = (
        test["SKU_ID"].apply(sku_key).map(sku_lookup)
    )

    # Convert dates to monthly periods
    train["Month"] = pd.to_datetime(train["Date"]).dt.to_period("M")
    test["Month"] = pd.to_datetime(test["Date"]).dt.to_period("M")

    # Validate business keys
    duplicate_count = train.duplicated(
        ["Month", "SKU_ID", "Region"]
    ).sum()

    print("\n========== STANDARDIZED DATA VALIDATION ==========")
    print("Training rows:", len(train))
    print("Unique SKUs:", train["SKU_ID"].nunique())
    print("Unique regions:", train["Region"].nunique())
    print("Duplicate monthly business keys:", duplicate_count)
    print("Missing target values:", train["Units_Sold"].isna().sum())

    if duplicate_count:
        raise ValueError("Duplicate monthly business keys detected.")

    # Build SKU-region coverage
    coverage = (
        train.groupby(["SKU_ID", "Region"])["Month"]
        .agg(first_month="min", last_month="max", observed_months="nunique")
        .reset_index()
    )

    coverage["expected_months"] = (
        coverage["last_month"].astype("int64")
        - coverage["first_month"].astype("int64")
        + 1
    )

    coverage["missing_months"] = (
        coverage["expected_months"] - coverage["observed_months"]
    )

    coverage["coverage_pct"] = (
        coverage["observed_months"]
        / coverage["expected_months"] * 100
    ).round(2)

    coverage["coverage_status"] = coverage[
        "missing_months"
    ].map(lambda x: "COMPLETE" if x == 0 else "INCOMPLETE")

    print("\n========== CANONICAL SKU-REGION COVERAGE ==========")
    print("SKU-region combinations:", len(coverage))

    print("\nCoverage summary:")
    print(
        coverage[
            ["observed_months", "expected_months",
             "missing_months", "coverage_pct"]
        ].describe().round(2).to_string()
    )

    print("\nComplete vs incomplete:")
    print(coverage["coverage_status"].value_counts().to_string())

    print("\nCoverage by region:")
    print(
        coverage.groupby("Region").agg(
            sku_region_combinations=("SKU_ID", "size"),
            complete_combinations=(
                "coverage_status",
                lambda x: (x == "COMPLETE").sum()
            ),
            avg_coverage_pct=("coverage_pct", "mean"),
            median_coverage_pct=("coverage_pct", "median"),
        ).round(2).to_string()
    )

    # Determine whether every test SKU-region combination has history
    train_pairs = set(
        zip(train["SKU_ID"], train["Region"])
    )

    test_pairs = set(
        zip(test["SKU_ID"], test["Region"])
    )

    pairs_without_history = sorted(test_pairs - train_pairs)

    print("\n========== TEST HISTORY VALIDATION ==========")
    print("Test rows:", len(test))
    print("Unique test SKUs:", test["SKU_ID"].nunique())
    print("Unique test SKU-region combinations:", len(test_pairs))
    print("Test combinations with training history:",
          len(test_pairs & train_pairs))
    print("Test combinations without training history:",
          len(pairs_without_history))

    if pairs_without_history:
        print("\nCombinations without history:")
        print(pd.DataFrame(
            pairs_without_history,
            columns=["SKU_ID", "Region"]
        ).to_string(index=False))

    # Save detailed coverage report
    REPORTS.mkdir(parents=True, exist_ok=True)

    coverage.to_csv(
        REPORTS / "standardized_sku_region_coverage.csv",
        index=False
    )

    print("\nSaved coverage report:")
    print(REPORTS / "standardized_sku_region_coverage.csv")


if __name__ == "__main__":
    main()
