
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS
)


def main():

    sales = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    stock = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    keys = ["Date", "SKU_ID", "Region"]

    sales["Date"] = pd.to_datetime(sales["Date"])
    stock["Date"] = pd.to_datetime(stock["Date"])

    for df in [sales, stock]:
        df["SKU_ID"] = (
            df["SKU_ID"].astype(str).str.strip().str.upper()
        )
        df["Region"] = df["Region"].astype(str).str.strip()

    merged = sales.merge(
        stock,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    # Compare actual sales with shipped quantity.
    merged["Quantity_Difference"] = (
        merged["Units_Sold"] - merged["Shipped_Units"]
    )

    mismatches = merged[
        merged["Quantity_Difference"].abs() > 0.01
    ].copy()

    mismatches["Absolute_Difference"] = (
        mismatches["Quantity_Difference"].abs()
    )

    columns = [
        "Date",
        "SKU_ID",
        "Region",
        "Units_Sold",
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Quantity_Difference",
        "Unit_Price_USD",
        "Revenue_USD"
    ]

    mismatches = mismatches.sort_values(
        "Absolute_Difference",
        ascending=False
    )

    REPORTS.mkdir(parents=True, exist_ok=True)

    mismatches[columns].to_csv(
        REPORTS / "sales_quantity_mismatches.csv",
        index=False
    )

    print("Total mismatches:", len(mismatches))

    print("\nLargest 20 mismatches:")
    print(
        mismatches[columns].head(20).to_string(index=False)
    )

    # Also inspect revenue differences.
    merged["Expected_Revenue"] = (
        merged["Shipped_Units"] * merged["Unit_Price_USD"]
    )

    merged["Revenue_Difference"] = (
        merged["Revenue_USD"] - merged["Expected_Revenue"]
    )

    revenue_mismatches = merged[
        merged["Revenue_Difference"].abs() > 0.02
    ].copy()

    revenue_mismatches["Absolute_Revenue_Difference"] = (
        revenue_mismatches["Revenue_Difference"].abs()
    )

    revenue_mismatches = revenue_mismatches.sort_values(
        "Absolute_Revenue_Difference",
        ascending=False
    )

    revenue_mismatches[columns + [
        "Expected_Revenue",
        "Revenue_Difference"
    ]].to_csv(
        REPORTS / "revenue_mismatches.csv",
        index=False
    )

    print("\nRevenue mismatches:", len(revenue_mismatches))

    print("\nLargest 10 revenue mismatches:")
    print(
        revenue_mismatches[
            columns + ["Expected_Revenue", "Revenue_Difference"]
        ].head(10).to_string(index=False)
    )

    print("\nReports saved in:", REPORTS)


if __name__ == "__main__":
    main()
