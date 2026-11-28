
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS


def main():
    path = DATA_PROCESSED / "train_cleaned_region_normalized.parquet"
    sales = pd.read_parquet(path)

    sales["Date"] = pd.to_datetime(sales["Date"])

    # Count observed months for every SKU-region combination
    coverage = (
        sales.groupby(["SKU_ID", "Region"])
        .agg(
            first_month=("Date", "min"),
            last_month=("Date", "max"),
            observed_months=("Date", "nunique"),
            total_units=("Units_Sold", "sum"),
            sales_records=("Date", "size"),
        )
        .reset_index()
    )

    # Expected months between the first and last observed month
    coverage["expected_months"] = coverage.apply(
        lambda row: len(
            pd.date_range(
                start=row["first_month"],
                end=row["last_month"],
                freq="MS"
            )
        ),
        axis=1
    )

    coverage["missing_months"] = (
        coverage["expected_months"] - coverage["observed_months"]
    )

    coverage["coverage_pct"] = (
        coverage["observed_months"]
        / coverage["expected_months"]
        * 100
    ).round(2)

    # Overall summary
    print("\n========== NORMALIZED SKU-REGION COVERAGE ==========")
    print("Training rows:", len(sales))
    print("Unique SKUs:", sales["SKU_ID"].nunique())
    print("Canonical regions:", sales["Region"].nunique())
    print("SKU-region combinations:", len(coverage))

    print("\nCoverage summary:")
    print(
        coverage[
            [
                "observed_months",
                "expected_months",
                "missing_months",
                "coverage_pct"
            ]
        ].describe().round(2).to_string()
    )

    print("\nComplete vs incomplete combinations:")
    print(
        coverage.assign(
            coverage_status=coverage["missing_months"].eq(0)
            .map({True: "COMPLETE", False: "INCOMPLETE"})
        )["coverage_status"].value_counts().to_string()
    )

    print("\nMissing month distribution (top 25):")
    print(
        coverage["missing_months"]
        .value_counts()
        .sort_index()
        .head(25)
        .to_string()
    )

    print("\nCoverage by region:")
    print(
        coverage.groupby("Region").agg(
            sku_region_combinations=("SKU_ID", "size"),
            complete_combinations=(
                "missing_months",
                lambda x: (x == 0).sum()
            ),
            avg_coverage_pct=("coverage_pct", "mean"),
            median_coverage_pct=("coverage_pct", "median"),
        ).round(2).to_string()
    )

    # Save detailed audit
    REPORTS.mkdir(parents=True, exist_ok=True)

    output_path = REPORTS / "normalized_sku_region_coverage.csv"
    coverage.to_csv(output_path, index=False)

    print("\nSaved detailed coverage report:")
    print(output_path)


if __name__ == "__main__":
    main()
