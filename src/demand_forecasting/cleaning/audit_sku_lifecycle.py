
import re
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_RAW,
    DATA_PROCESSED,
    REPORTS,
)


def normalize_sku(value):
    """Normalize SKU formatting without changing the original value."""
    if pd.isna(value):
        return None

    value = str(value).strip().upper()
    match = re.fullmatch(r"([A-Z]+)[\s_-]*(\d+)", value)

    if not match:
        return value

    prefix, number = match.groups()
    return f"{prefix}-{number.zfill(3)}"


def main():
    sales = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    master = pd.read_csv(
        DATA_RAW / "sku_master.csv"
    )

    print("\n========== SKU LIFECYCLE AUDIT ==========")

    # Convert dates to monthly periods.
    sales["Month"] = pd.to_datetime(
        sales["Date"]
    ).dt.to_period("M")

    master["Launch_Month"] = pd.to_datetime(
        master["Launch_Date"],
        errors="coerce"
    ).dt.to_period("M")

    master["EOL_Month"] = pd.to_datetime(
        master["EOL_Date"],
        errors="coerce"
    ).dt.to_period("M")

    # Normalize SKU identifiers for matching.
    sales["SKU_CANON"] = sales["SKU_ID"].apply(
        normalize_sku
    )

    master["SKU_CANON"] = master["SKU_ID"].apply(
        normalize_sku
    )

    # Check whether canonical SKU identifiers are unique.
    duplicate_master = master[
        master.duplicated("SKU_CANON", keep=False)
    ]

    print("Sales rows:", len(sales))
    print("Unique sales SKUs:", sales["SKU_CANON"].nunique())
    print("Master SKUs:", len(master))
    print(
        "Duplicate canonical master SKUs:",
        duplicate_master["SKU_CANON"].nunique()
    )

    # Keep only unique master mappings for the main audit.
    master_unique = master.drop_duplicates(
        "SKU_CANON",
        keep=False
    )

    lifecycle = sales.merge(
        master_unique[
            [
                "SKU_CANON",
                "Launch_Month",
                "EOL_Month",
                "Lifecycle_Status",
                "Replaces_SKU",
            ]
        ],
        on="SKU_CANON",
        how="left",
        indicator=True
    )

    unmatched = lifecycle[
        lifecycle["_merge"] == "left_only"
    ]

    print("\n========== MASTER MATCHING ==========")
    print("Matched sales rows:", (lifecycle["_merge"] == "both").sum())
    print("Unmatched sales rows:", len(unmatched))
    print("Unmatched canonical SKUs:", unmatched["SKU_CANON"].nunique())

    matched = lifecycle[
        lifecycle["_merge"] == "both"
    ].copy()

    # Identify sales outside the recorded lifecycle.
    matched["Before_Launch"] = (
        matched["Launch_Month"].notna()
        & (matched["Month"] < matched["Launch_Month"])
    )

    matched["After_EOL"] = (
        matched["EOL_Month"].notna()
        & (matched["Month"] > matched["EOL_Month"])
    )

    print("\n========== LIFECYCLE DATE VALIDATION ==========")
    print("Sales before launch:", matched["Before_Launch"].sum())
    print("Sales after EOL:", matched["After_EOL"].sum())

    # Aggregate observed months for each SKU-region.
    coverage = (
        matched.groupby(["SKU_CANON", "Region"])
        .agg(
            first_observed=("Month", "min"),
            last_observed=("Month", "max"),
            observed_months=("Month", "nunique"),
            total_units=("Units_Sold", "sum"),
            launch_month=("Launch_Month", "first"),
            eol_month=("EOL_Month", "first"),
            lifecycle_status=("Lifecycle_Status", "first"),
        )
        .reset_index()
    )

    history_start = sales["Month"].min()
    history_end = sales["Month"].max()

    # Clip expected lifecycle to the available sales history.
    coverage["expected_start"] = coverage["launch_month"].fillna(
        history_start
    )

    coverage["expected_start"] = coverage[
        "expected_start"
    ].apply(lambda x: max(x, history_start))

    coverage["expected_end"] = coverage["eol_month"].fillna(
        history_end
    )

    coverage["expected_end"] = coverage[
        "expected_end"
    ].apply(lambda x: min(x, history_end))

    coverage["expected_months"] = (
        (coverage["expected_end"].dt.year -
         coverage["expected_start"].dt.year) * 12
        + coverage["expected_end"].dt.month
        - coverage["expected_start"].dt.month + 1
    )

    # Count observed months inside the expected lifecycle.
    active_sales = matched[
        (matched["Month"] >= matched["Launch_Month"].fillna(history_start))
        & (matched["Month"] <= matched["EOL_Month"].fillna(history_end))
    ]

    active_counts = (
        active_sales.groupby(["SKU_CANON", "Region"])["Month"]
        .nunique()
        .rename("observed_active_months")
        .reset_index()
    )

    coverage = coverage.merge(
        active_counts,
        on=["SKU_CANON", "Region"],
        how="left"
    )

    coverage["observed_active_months"] = (
        coverage["observed_active_months"].fillna(0).astype(int)
    )

    coverage["missing_active_months"] = (
        coverage["expected_months"]
        - coverage["observed_active_months"]
    ).clip(lower=0)

    coverage["coverage_pct"] = (
        coverage["observed_active_months"]
        / coverage["expected_months"].replace(0, pd.NA)
        * 100
    )

    print("\n========== ACTIVE LIFECYCLE COVERAGE ==========")
    print("SKU-region combinations:", len(coverage))

    print(
        "Combinations with missing active months:",
        (coverage["missing_active_months"] > 0).sum()
    )

    print(
        "\nMissing active month distribution:"
    )

    print(
        coverage["missing_active_months"]
        .value_counts()
        .sort_index()
        .head(25)
        .to_string()
    )

    print("\nCoverage percentage summary:")
    print(
        coverage["coverage_pct"]
        .describe()
        .round(2)
        .to_string()
    )

    # Save reports.
    coverage.to_csv(
        REPORTS / "sku_lifecycle_coverage.csv",
        index=False
    )

    unmatched[
        ["SKU_ID", "SKU_CANON", "Date", "Region"]
    ].drop_duplicates().to_csv(
        REPORTS / "unmatched_sales_skus.csv",
        index=False
    )

    matched[
        matched["Before_Launch"] | matched["After_EOL"]
    ][
        [
            "SKU_ID",
            "SKU_CANON",
            "Date",
            "Region",
            "Launch_Month",
            "EOL_Month",
            "Before_Launch",
            "After_EOL",
        ]
    ].to_csv(
        REPORTS / "sales_outside_lifecycle.csv",
        index=False
    )

    duplicate_master.to_csv(
        REPORTS / "duplicate_master_skus.csv",
        index=False
    )

    print("\nReports saved:")
    print(REPORTS / "sku_lifecycle_coverage.csv")
    print(REPORTS / "unmatched_sales_skus.csv")
    print(REPORTS / "sales_outside_lifecycle.csv")
    print(REPORTS / "duplicate_master_skus.csv")


if __name__ == "__main__":
    main()
