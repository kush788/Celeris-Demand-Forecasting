
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    test = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features.parquet"
    )

    print("\n========== TEST LAG AUDIT BY MONTH ==========")

    test["Date"] = pd.to_datetime(test["Date"])

    for date, group in test.groupby("Date", sort=True):
        total = len(group)

        lag1_available = group["demand_lag_1"].notna().sum()
        lag12_available = group["demand_lag_12"].notna().sum()
        rolling3_available = (
            group["demand_rolling_mean_3"].notna().sum()
        )

        print(
            f"{date:%Y-%m} | "
            f"Rows: {total:5d} | "
            f"Lag-1 available: {lag1_available:5d} "
            f"({lag1_available / total * 100:6.2f}%) | "
            f"Lag-12 available: {lag12_available:5d} "
            f"({lag12_available / total * 100:6.2f}%) | "
            f"Rolling-3 available: {rolling3_available:5d} "
            f"({rolling3_available / total * 100:6.2f}%)"
        )

    first_month = test["Date"].min()
    first = test[test["Date"] == first_month]

    print("\n========== FIRST FORECAST MONTH ==========")
    print("Month:", first_month.strftime("%Y-%m"))
    print("Rows:", len(first))
    print(
        "Lag-1 missing:",
        int(first["demand_lag_1"].isna().sum()),
    )
    print(
        "Lag-1 available:",
        int(first["demand_lag_1"].notna().sum()),
    )
    print(
        "History count zero:",
        int((first["demand_history_count"] == 0).sum()),
    )

    print("\nSample rows:")
    print(
        first[
            [
                "SKU_ID",
                "Region",
                "demand_lag_1",
                "demand_lag_12",
                "demand_history_count",
            ]
        ].head(15).to_string(index=False)
    )


if __name__ == "__main__":
    main()
