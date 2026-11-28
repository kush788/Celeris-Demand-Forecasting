
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW


def inspect(name, df, key_columns=None):
    print(f"\n{'=' * 65}")
    print(name)
    print("=" * 65)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    if key_columns:
        print("\nUnique values:")
        for column in key_columns:
            if column in df.columns:
                print(
                    f"{column}:",
                    df[column].nunique(dropna=True)
                )

    print("\nMissing values:")
    print(df.isna().sum().to_string())


def main():
    sales = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    stockouts = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    macro = pd.read_parquet(
        DATA_PROCESSED / "macro_monthly.parquet"
    )

    events = pd.read_parquet(
        DATA_PROCESSED / "events_monthly.parquet"
    )

    sku_master = pd.read_csv(
        DATA_RAW / "sku_master.csv"
    )

    inspect(
        "SALES",
        sales,
        ["SKU_ID", "Region", "Customer_Name", "Sales_Channel",
         "Product_Family", "Business_Unit"]
    )

    inspect(
        "STOCKOUTS",
        stockouts,
        ["SKU_ID", "Region"]
    )

    inspect(
        "SKU MASTER",
        sku_master,
        ["SKU_ID", "Product_Family", "Business_Unit",
         "Size_Class", "Powertrain_Application", "Lifecycle_Status"]
    )

    inspect("MACRO", macro)
    inspect("EVENTS", events)

    print("\n========== JOIN KEY CHECKS ==========")

    print(
        "Sales unique SKU-region-month keys:",
        sales[["SKU_ID", "Region", "Date"]].drop_duplicates().shape[0]
    )

    print(
        "Stockout unique SKU-region-month keys:",
        stockouts[["SKU_ID", "Region", "Date"]].drop_duplicates().shape[0]
    )

    print(
        "Sales unique customers:",
        sales["Customer_Name"].nunique()
    )

    print(
        "Sales unique channels:",
        sales["Sales_Channel"].nunique()
    )


if __name__ == "__main__":
    main()
