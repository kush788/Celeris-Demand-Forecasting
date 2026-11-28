
import json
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

    # Normalize merge keys
    sales["Date"] = pd.to_datetime(sales["Date"])
    stock["Date"] = pd.to_datetime(stock["Date"])

    for df in [sales, stock]:
        df["SKU_ID"] = df["SKU_ID"].astype(str).str.strip().str.upper()
        df["Region"] = df["Region"].astype(str).str.strip()

    # Keep only fields needed for comparison
    sales_subset = sales[
        keys + ["Units_Sold", "Revenue_USD", "Unit_Price_USD"]
    ]

    stock_subset = stock[
        keys + [
            "Requested_Units",
            "Carried_In_Units",
            "Shipped_Units",
            "Backordered_Units",
            "Lost_Units",
            "Fill_Rate_Pct"
        ]
    ]

    merged = sales_subset.merge(
        stock_subset,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    print("\n========== SALES / STOCKOUT VALIDATION ==========")

    print("Matched records:", len(merged))

    # Compare sales quantity against inventory quantities
    comparisons = {
        "Units_Sold_vs_Shipped": "Shipped_Units",
        "Units_Sold_vs_Requested": "Requested_Units",
        "Units_Sold_vs_Requested_Plus_Carried": None,
        "Units_Sold_vs_Total_Accounted": None
    }

    merged["Requested_Plus_Carried"] = (
        merged["Requested_Units"]
        + merged["Carried_In_Units"]
    )

    merged["Total_Accounted"] = (
        merged["Shipped_Units"]
        + merged["Backordered_Units"]
        + merged["Lost_Units"]
    )

    for name, column in comparisons.items():

        if column is None:
            column = (
                "Requested_Plus_Carried"
                if "Requested_Plus_Carried" in name
                else "Total_Accounted"
            )

        valid = merged[
            ["Units_Sold", column]
        ].dropna()

        if len(valid) == 0:
            continue

        difference = (
            valid["Units_Sold"] - valid[column]
        )

        exact = int(
            np.isclose(
                difference, 0, atol=0.01
            ).sum()
        )

        print(f"\n{name}")
        print("Valid comparisons:", len(valid))
        print("Exact matches:", exact)
        print(
            "Match percentage:",
            round(exact / len(valid) * 100, 2)
        )
        print(
            "Mean absolute difference:",
            round(difference.abs().mean(), 3)
        )
        print(
            "Correlation:",
            round(
                valid["Units_Sold"].corr(valid[column]),
                4
            )
        )

    # Compare revenue with shipped units and unit price
    merged["Expected_Revenue"] = (
        merged["Shipped_Units"]
        * merged["Unit_Price_USD"]
    )

    revenue_valid = merged[
        ["Revenue_USD", "Expected_Revenue"]
    ].dropna()

    if len(revenue_valid):
        revenue_diff = (
            revenue_valid["Revenue_USD"]
            - revenue_valid["Expected_Revenue"]
        )

        print("\nRevenue versus shipped units:")
        print("Valid comparisons:", len(revenue_valid))
        print(
            "Exact matches:",
            int(np.isclose(revenue_diff, 0, atol=0.02).sum())
        )
        print(
            "Mean absolute difference:",
            round(revenue_diff.abs().mean(), 3)
        )

    # Identify zero and negative quantity records
    print("\n========== QUANTITY DISTRIBUTION ==========")

    for col in [
        "Units_Sold",
        "Requested_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units"
    ]:

        values = pd.to_numeric(
            merged[col], errors="coerce"
        )

        print(
            col,
            {
                "zero": int((values == 0).sum()),
                "negative": int((values < 0).sum()),
                "missing": int(values.isna().sum())
            }
        )

    # Save matched comparison dataset
    REPORTS.mkdir(parents=True, exist_ok=True)

    merged.to_csv(
        REPORTS / "sales_stockout_comparison.csv",
        index=False
    )

    print("\nSample comparisons:")
    print(
        merged[
            [
                "Date",
                "SKU_ID",
                "Region",
                "Units_Sold",
                "Requested_Units",
                "Carried_In_Units",
                "Shipped_Units",
                "Backordered_Units",
                "Lost_Units"
            ]
        ].head(25).to_string(index=False)
    )

    print("\nValidation report saved successfully.")


if __name__ == "__main__":
    main()
