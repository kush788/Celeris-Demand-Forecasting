
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def main():
    test = pd.read_csv(DATA_RAW / "test.csv")

    print("\n========== TEST DATASET SCHEMA ==========")

    print("Shape:", test.shape)

    print("\nColumns:")
    print(test.columns.tolist())

    print("\nData types:")
    print(test.dtypes.to_string())

    print("\nMissing values:")
    print(test.isna().sum().to_string())

    print("\nSample records:")
    print(test.head(10).to_string(index=False))

    print("\nUnique values in categorical columns:")

    for column in test.select_dtypes(
        include=["object", "string"]
    ).columns:
        print(f"\n{column}: {test[column].nunique()}")

        if test[column].nunique() <= 30:
            print(sorted(test[column].dropna().unique().tolist()))

    print("\nDate range:")
    dates = pd.to_datetime(test["Date"], errors="coerce")
    print("Minimum:", dates.min())
    print("Maximum:", dates.max())

    print("\nUnique SKU-region combinations:")
    print(test[["SKU_ID", "Region"]].drop_duplicates().shape[0])


if __name__ == "__main__":
    main()
