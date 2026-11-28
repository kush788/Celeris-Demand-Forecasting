
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, DATA_PROCESSED


def main():
    sales = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    sales["Date"] = pd.to_datetime(sales["Date"])
    master["Launch_Date"] = pd.to_datetime(
        master["Launch_Date"], errors="coerce"
    )
    master["EOL_Date"] = pd.to_datetime(
        master["EOL_Date"], errors="coerce"
    )

    # Normalize monthly dates.
    sales["Month"] = sales["Date"].dt.to_period("M")
    master["Launch_Month"] = (
        master["Launch_Date"].dt.to_period("M")
    )

    # Find sales before launch.
    check = sales.merge(
        master[["SKU_ID", "Launch_Date", "EOL_Date"]],
        on="SKU_ID",
        how="left"
    )

    before_launch = check[
        check["Date"].dt.to_period("M")
        < check["Launch_Date"].dt.to_period("M")
    ]

    print("\n========== SALES BEFORE SKU LAUNCH ==========")
    print("Records:", len(before_launch))

    if not before_launch.empty:
        print(
            before_launch[
                [
                    "SKU_ID",
                    "Date",
                    "Launch_Date",
                    "Region",
                    "Units_Sold",
                    "Revenue_USD",
                ]
            ].sort_values(["SKU_ID", "Date"]).to_string(index=False)
        )

        print("\nAffected SKUs:")
        print(
            before_launch["SKU_ID"]
            .value_counts()
            .to_string()
        )

    # Find SKUs in the master with no sales history.
    sales_skus = set(sales["SKU_ID"].dropna().unique())
    master_skus = set(master["SKU_ID"].dropna().unique())

    no_sales = master[
        master["SKU_ID"].isin(master_skus - sales_skus)
    ]

    print("\n========== MASTER SKUS WITHOUT SALES ==========")
    print("Count:", len(no_sales))

    if not no_sales.empty:
        print(
            no_sales[
                [
                    "SKU_ID",
                    "Launch_Date",
                    "EOL_Date",
                    "Lifecycle_Status",
                    "Replaces_SKU",
                ]
            ].to_string(index=False)
        )

    # Show lifecycle date distribution.
    print("\n========== SKU MASTER LIFECYCLE ==========")
    print("Missing launch dates:", master["Launch_Date"].isna().sum())
    print("Missing EOL dates:", master["EOL_Date"].isna().sum())

    print("\nLifecycle status:")
    print(master["Lifecycle_Status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
