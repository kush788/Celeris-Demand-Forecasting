import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    df = pd.read_parquet(DATA_PROCESSED / "train_cleaned.parquet")

    print("\n========== CLEANED KEY RECONCILIATION ==========")
    print("Total cleaned rows:", len(df))

    key_columns = ["Date", "SKU_ID", "Region"]

    for col in key_columns:
        print(f"Missing {col}: {df[col].isna().sum()}")

    valid_keys = df[key_columns].notna().all(axis=1)

    print("\nRows with all business keys:", valid_keys.sum())
    print("Rows with at least one missing key:", (~valid_keys).sum())

    duplicate_mask = df.loc[valid_keys].duplicated(
        subset=key_columns,
        keep=False
    )

    print("Rows in duplicate business-key groups:", duplicate_mask.sum())
    print(
        "Duplicate business-key groups:",
        df.loc[valid_keys].duplicated(
            subset=key_columns,
            keep="first"
        ).sum()
    )

    print("\nTarget column:")
    print("Missing Units_Sold:", df["Units_Sold"].isna().sum())

    print("\nRows by month:")
    print(
        df.groupby("Date").size()
        .agg(["min", "median", "max"])
    )

    print("\nDate range:")
    print(df["Date"].min(), "to", df["Date"].max())


if __name__ == "__main__":
    main()