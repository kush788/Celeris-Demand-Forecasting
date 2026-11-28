
import numpy as np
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

    # -------------------------------------------------
    # 1. QUANTITY ANOMALIES
    # -------------------------------------------------

    merged["Quantity_Difference"] = (
        merged["Units_Sold"] - merged["Shipped_Units"]
    )

    quantity_anomalies = merged[
        merged["Quantity_Difference"].abs() > 0.01
    ].copy()

    print("\n========== QUANTITY ANOMALIES ==========")

    print("Total:", len(quantity_anomalies))

    print("\nMismatch distribution by SKU:")

    print(
        quantity_anomalies.groupby("SKU_ID")
        .agg(
            mismatch_count=("SKU_ID", "size"),
            average_difference=("Quantity_Difference", "mean"),
            maximum_difference=("Quantity_Difference", "max")
        )
        .sort_values("mismatch_count", ascending=False)
        .head(20)
        .to_string()
    )

    print("\nNegative sales records:")

    negative = merged[merged["Units_Sold"] < 0]

    print("Count:", len(negative))

    if len(negative):
        print(
            negative[
                [
                    "Date", "SKU_ID", "Region",
                    "Units_Sold", "Shipped_Units",
                    "Revenue_USD", "Unit_Price_USD"
                ]
            ].to_string(index=False)
        )

    # -------------------------------------------------
    # 2. REVENUE SCALING INVESTIGATION
    # -------------------------------------------------

    merged["Expected_Revenue"] = (
        merged["Shipped_Units"]
        * merged["Unit_Price_USD"]
    )

    valid = merged[
        (merged["Expected_Revenue"] > 0)
        & (merged["Revenue_USD"].notna())
    ].copy()

    valid["Revenue_Ratio"] = (
        valid["Revenue_USD"] / valid["Expected_Revenue"]
    )

    valid["Revenue_Ratio_Rounded"] = (
        valid["Revenue_Ratio"].round(4)
    )

    print("\n========== REVENUE SCALING ==========")

    print("\nMost common revenue ratios:")

    print(
        valid["Revenue_Ratio_Rounded"]
        .value_counts()
        .head(20)
        .to_string()
    )

    print("\nRevenue ratios close to 0.01:")

    print(
        np.isclose(
            valid["Revenue_Ratio"], 0.01,
            rtol=0.001, atol=0.00001
        ).sum()
    )

    print("\nRevenue ratios close to 1:")

    print(
        np.isclose(
            valid["Revenue_Ratio"], 1,
            rtol=0.001, atol=0.00001
        ).sum()
    )

    # Investigate whether the scale is SKU-specific.
    print("\nRevenue ratio summary by SKU:")

    sku_ratios = (
        valid.groupby("SKU_ID")
        .agg(
            records=("Revenue_Ratio", "size"),
            median_ratio=("Revenue_Ratio", "median"),
            minimum_ratio=("Revenue_Ratio", "min"),
            maximum_ratio=("Revenue_Ratio", "max")
        )
        .sort_values("median_ratio")
    )

    print(sku_ratios.head(20).to_string())

    # -------------------------------------------------
    # 3. PRICE DISTRIBUTION
    # -------------------------------------------------

    print("\n========== UNIT PRICE DISTRIBUTION ==========")

    print(
        merged["Unit_Price_USD"].describe(
            percentiles=[0.5, 0.9, 0.95, 0.99]
        )
    )

    print("\nHighest unit prices:")

    print(
        merged.nlargest(15, "Unit_Price_USD")[
            [
                "SKU_ID", "Region", "Date",
                "Unit_Price_USD", "Revenue_USD",
                "Shipped_Units"
            ]
        ].to_string(index=False)
    )

    # -------------------------------------------------
    # 4. SAVE DIAGNOSTIC REPORTS
    # -------------------------------------------------

    REPORTS.mkdir(parents=True, exist_ok=True)

    quantity_anomalies.to_csv(
        REPORTS / "quantity_anomalies_detailed.csv",
        index=False
    )

    valid.to_csv(
        REPORTS / "revenue_ratio_analysis.csv",
        index=False
    )

    sku_ratios.to_csv(
        REPORTS / "revenue_ratio_by_sku.csv"
    )

    print("\nAll diagnostic reports saved in:", REPORTS)


if __name__ == "__main__":
    main()
