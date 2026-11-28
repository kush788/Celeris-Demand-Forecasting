
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    train = pd.read_parquet(
        DATA_PROCESSED / "train_modeling_base.parquet"
    )

    test = pd.read_parquet(
        DATA_PROCESSED / "test_modeling_base.parquet"
    )

    new_skus = ["BSS-012", "ELA-017", "PMP-019", "THM-011"]

    columns = [
        "SKU_ID",
        "Product_Family",
        "Business_Unit",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
        "EOL_Date",
        "Replaces_SKU",
        "Lifecycle_Status",
    ]

    print("\n========== COLD-START PRODUCT ATTRIBUTES ==========")

    master = (
        pd.concat([train, test], ignore_index=True)
        [columns]
        .drop_duplicates("SKU_ID")
    )

    cold_start = master[
        master["SKU_ID"].isin(new_skus)
    ].sort_values("SKU_ID")

    print(cold_start.to_string(index=False))

    print("\n========== COMPARABLE SKU COUNTS ==========")

    for _, sku in cold_start.iterrows():
        comparable = master[
            (master["Product_Family"] == sku["Product_Family"])
            & (master["SKU_ID"] != sku["SKU_ID"])
        ]

        print(
            f"\n{sku['SKU_ID']} | {sku['Product_Family']}"
        )
        print("Other SKUs in same family:", len(comparable))

        if not comparable.empty:
            print(
                comparable[
                    [
                        "SKU_ID",
                        "Size_Class",
                        "Powertrain_Application",
                        "Launch_Date",
                    ]
                ].to_string(index=False)
            )

    print("\n========== REGIONAL FAMILY HISTORY ==========")

    for sku in new_skus:
        metadata = cold_start[
            cold_start["SKU_ID"] == sku
        ].iloc[0]

        family = metadata["Product_Family"]

        family_history = train[
            train["Product_Family"] == family
        ]

        summary = (
            family_history.groupby("Region")
            .agg(
                observations=("Units_Sold", "count"),
                sku_count=("SKU_ID", "nunique"),
                mean_units=("Units_Sold", "mean"),
                median_units=("Units_Sold", "median"),
            )
            .reset_index()
        )

        print(f"\n{sku} | {family}")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
