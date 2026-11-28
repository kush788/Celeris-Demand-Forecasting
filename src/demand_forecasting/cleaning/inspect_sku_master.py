
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def main():

    file_path = DATA_RAW / "sku_master.csv"

    sku = pd.read_csv(file_path)

    print("\n========== SKU MASTER SCHEMA ==========")

    print(sku.dtypes)

    print("\nColumns:")
    print(sku.columns.tolist())

    print("\nFirst 10 records:")
    print(sku.head(10).to_string(index=False))

    print("\nNumeric column statistics:")
    print(sku.describe(include="all").to_string())

    print("\nMissing values:")
    print(sku.isna().sum().to_string())


if __name__ == "__main__":
    main()
