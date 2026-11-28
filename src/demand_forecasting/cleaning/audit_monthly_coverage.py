
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS


def main():
    df = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    print("\n========== MONTHLY COVERAGE AUDIT ==========")

    print("Cleaned records:", len(df))
    print("Unique SKUs:", df["SKU_ID"].nunique())
    print("Unique regions:", df["Region"].nunique())
    print("Unique dates:", df["Date"].nunique())

    print("\nHistorical date range:")
    print("Start:", df["Date"].min())
    print("End:", df["Date"].max())

    # Number of records per month.
    monthly = (
        df.groupby("Date")
        .size()
        .rename("records")
        .reset_index()
    )

    print("\nRecords per month:")
    print(monthly.to_string(index=False))

    # Coverage per SKU and region.
    coverage = (
        df.groupby(["SKU_ID", "Region"])
        .agg(
            first_month=("Date", "min"),
            last_month=("Date", "max"),
            observed_months=("Date", "nunique"),
            total_records=("Date", "size"),
            total_units=("Units_Sold", "sum")
        )
        .reset_index()
    )

    coverage["expected_months"] = (
        (coverage["last_month"].dt.year -
         coverage["first_month"].dt.year) * 12
        + coverage["last_month"].dt.month
        - coverage["first_month"].dt.month + 1
    )

    coverage["missing_months"] = (
        coverage["expected_months"] -
        coverage["observed_months"]
    )

    print("\n========== SKU-REGION COVERAGE ==========")
    print("SKU-region combinations:", len(coverage))

    print("\nMissing month distribution:")
    print(
        coverage["missing_months"]
        .value_counts()
        .sort_index()
        .head(20)
        .to_string()
    )

    print("\nCombinations with missing months:")
    print((coverage["missing_months"] > 0).sum())

    print("\nCoverage summary:")
    print(
        coverage[
            ["observed_months", "expected_months",
             "missing_months"]
        ].describe().round(2).to_string()
    )

    monthly.to_csv(
        REPORTS / "monthly_record_coverage.csv",
        index=False
    )

    coverage.to_csv(
        REPORTS / "sku_region_coverage.csv",
        index=False
    )

    print("\nReports saved:")
    print(REPORTS / "monthly_record_coverage.csv")
    print(REPORTS / "sku_region_coverage.csv")


if __name__ == "__main__":
    main()
