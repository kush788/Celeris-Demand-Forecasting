
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def main():

    sales = pd.read_csv(DATA_RAW / "train.csv")

    print("\n========== RAW SALES PRICE ANALYSIS ==========")

    print("\nUnit price statistics:")
    print(
        sales["Unit_Price_USD"].describe(
            percentiles=[0.5, 0.9, 0.95, 0.99]
        )
    )

    print("\nHighest raw prices:")
    print(
        sales.nlargest(20, "Unit_Price_USD")[
            [
                "Record_ID",
                "Date",
                "SKU_ID",
                "Region",
                "Units_Sold",
                "Unit_Price_USD",
                "Revenue_USD"
            ]
        ].to_string(index=False)
    )

    print("\nPrice distribution by SKU:")
    print(
        sales.groupby("SKU_ID")["Unit_Price_USD"]
        .agg(["count", "median", "min", "max"])
        .sort_values("median", ascending=False)
        .head(20)
        .to_string()
    )


if __name__ == "__main__":
    main()
