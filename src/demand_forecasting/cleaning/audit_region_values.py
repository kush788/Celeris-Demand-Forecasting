
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW


def normalize_region(value):
    if pd.isna(value):
        return None

    return " ".join(str(value).strip().upper().split())


def main():
    sales = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    test = pd.read_csv(DATA_RAW / "test.csv")

    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    print("\n========== TRAIN REGION VALUES ==========")

    train_regions = (
        sales["Region"]
        .value_counts(dropna=False)
        .rename_axis("raw_region")
        .reset_index(name="records")
    )

    train_regions["normalized_region"] = (
        train_regions["raw_region"].apply(normalize_region)
    )

    print(train_regions.to_string(index=False))

    print("\nUnique raw training regions:", sales["Region"].nunique())

    print("\n========== TEST REGION VALUES ==========")

    test_regions = (
        test["Region"]
        .value_counts(dropna=False)
        .rename_axis("raw_region")
        .reset_index(name="records")
    )

    test_regions["normalized_region"] = (
        test_regions["raw_region"].apply(normalize_region)
    )

    print(test_regions.to_string(index=False))

    print("\nUnique test regions:", test["Region"].nunique())

    print("\n========== REGION NORMALIZATION SUMMARY ==========")

    print(
        sales.groupby(
            sales["Region"].apply(normalize_region)
        ).size().sort_values(ascending=False).to_string()
    )


if __name__ == "__main__":
    main()
