
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def main():
    test = pd.read_csv(DATA_RAW / "test.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    test["Date"] = pd.to_datetime(
        test["Date"], errors="coerce"
    )

    master["Launch_Date"] = pd.to_datetime(
        master["Launch_Date"], errors="coerce"
    )

    planned = master[
        master["Lifecycle_Status"].eq("Planned Launch")
    ].copy()

    print("\n========== TEST SKU LIFECYCLE AUDIT ==========")

    print("Test rows:", len(test))
    print("Test unique SKUs:", test["SKU_ID"].nunique())
    print("Test date range:", test["Date"].min(), "to", test["Date"].max())

    test_skus = set(test["SKU_ID"].dropna().unique())

    planned["Present_In_Test"] = planned["SKU_ID"].isin(test_skus)

    print("\n========== PLANNED LAUNCH SKUS ==========")

    print(
        planned[
            [
                "SKU_ID",
                "Launch_Date",
                "Lifecycle_Status",
                "Replaces_SKU",
                "Present_In_Test",
            ]
        ].to_string(index=False)
    )

    planned_test = test.merge(
        planned[
            ["SKU_ID", "Launch_Date", "Replaces_SKU"]
        ],
        on="SKU_ID",
        how="inner"
    )

    if not planned_test.empty:
        planned_test["Before_Launch"] = (
            planned_test["Date"] < planned_test["Launch_Date"]
        )

        print("\nPlanned SKU test records:")
        print(
            planned_test.groupby("SKU_ID")
            .agg(
                test_rows=("Date", "size"),
                first_test_month=("Date", "min"),
                last_test_month=("Date", "max"),
                launch_date=("Launch_Date", "first"),
                records_before_launch=("Before_Launch", "sum"),
            )
            .to_string()
        )
    else:
        print("\nNo planned-launch SKUs found in test.csv.")

    print("\n========== SKU MASTER / TEST MATCHING ==========")

    missing_from_master = test_skus - set(master["SKU_ID"])

    print("Test SKUs missing from master:", len(missing_from_master))

    if missing_from_master:
        print(sorted(missing_from_master))


if __name__ == "__main__":
    main()
