
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    df = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    cutoff = pd.Timestamp("2025-10-01")
    validation_start = pd.Timestamp("2025-11-01")
    validation_end = pd.Timestamp("2026-10-01")

    training = df[df["Date"] <= cutoff].copy()

    validation = df[
        df["Date"].between(validation_start, validation_end)
    ].copy()

    print("\n========== BACKTEST WINDOW AUDIT ==========")

    print("\n--- DATA SPLIT ---")
    print("Training rows:", len(training))
    print("Validation rows:", len(validation))
    print("Training dates:", training["Date"].min(), "to", training["Date"].max())
    print("Validation dates:", validation["Date"].min(), "to", validation["Date"].max())

    print("\n--- VALIDATION MONTHLY COVERAGE ---")

    monthly = (
        validation.groupby("Date")
        .agg(
            rows=("SKU_ID", "size"),
            skus=("SKU_ID", "nunique"),
            regions=("Region", "nunique"),
            missing_targets=("Units_Sold", lambda x: x.isna().sum()),
            negative_targets=("Units_Sold", lambda x: (x < 0).sum()),
            zero_targets=("Units_Sold", lambda x: (x == 0).sum()),
        )
    )

    print(monthly.to_string())

    print("\n--- SKU-REGION COVERAGE ---")

    train_pairs = set(
        zip(training["SKU_ID"], training["Region"])
    )

    validation_pairs = set(
        zip(validation["SKU_ID"], validation["Region"])
    )

    unseen_pairs = validation_pairs - train_pairs

    print("Training SKU-region pairs:", len(train_pairs))
    print("Validation SKU-region pairs:", len(validation_pairs))
    print("Unseen validation pairs:", len(unseen_pairs))

    if unseen_pairs:
        print("\nUnseen pairs:")
        for sku, region in sorted(unseen_pairs):
            print(sku, "|", region)

    print("\n--- TARGET QUALITY ---")
    print("Missing targets:", validation["Units_Sold"].isna().sum())
    print("Negative targets:", (validation["Units_Sold"] < 0).sum())
    print("Zero targets:", (validation["Units_Sold"] == 0).sum())
    print("Minimum target:", validation["Units_Sold"].min())
    print("Maximum target:", validation["Units_Sold"].max())

    print("\n--- VALIDATION FEATURE MISSINGNESS ---")

    macro_columns = [
        "ISM_Manufacturing_PMI",
        "Auto_Production_YoY_Pct",
        "Vehicle_Inventory_Days",
        "Raw_Material_Cost_Index",
        "New_Vehicle_Orders_Index",
        "Industrial_Util_Rate_Pct",
        "Fuel_Price_Index",
        "EV_Adoption_Index",
    ]

    for column in macro_columns:
        print(
            column,
            ":",
            validation[column].isna().sum(),
        )

    print("\nBacktest window audit completed.")


if __name__ == "__main__":
    main()
