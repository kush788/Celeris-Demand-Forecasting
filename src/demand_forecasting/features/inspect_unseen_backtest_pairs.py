
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    df = pd.read_parquet(
        DATA_PROCESSED / "train_modeling_base.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])

    cutoff = pd.Timestamp("2025-10-01")

    historical = df[df["Date"] <= cutoff].copy()
    validation = df[
        df["Date"].between("2025-11-01", "2026-10-01")
    ].copy()

    historical_pairs = set(
        zip(historical["SKU_ID"], historical["Region"])
    )

    validation_pairs = set(
        zip(validation["SKU_ID"], validation["Region"])
    )

    unseen_pairs = sorted(validation_pairs - historical_pairs)

    print("\n========== UNSEEN BACKTEST SKU-REGION AUDIT ==========")
    print("Unseen combinations:", len(unseen_pairs))

    results = []

    for sku, region in unseen_pairs:
        sku_history = historical[
            historical["SKU_ID"] == sku
        ]

        pair_validation = validation[
            (validation["SKU_ID"] == sku)
            & (validation["Region"] == region)
        ]

        other_regions = sorted(
            sku_history["Region"].unique().tolist()
        )

        first_validation_date = pair_validation["Date"].min()

        row = pair_validation.iloc[0]

        results.append({
            "SKU_ID": sku,
            "Unseen_Region": region,
            "Historical_SKU_Rows": len(sku_history),
            "Historical_Regions": ", ".join(other_regions),
            "Historical_Region_Count": len(other_regions),
            "SKU_First_Historical_Date": (
                sku_history["Date"].min()
                if not sku_history.empty else None
            ),
            "SKU_Last_Historical_Date": (
                sku_history["Date"].max()
                if not sku_history.empty else None
            ),
            "Launch_Date": row.get("Launch_Date"),
            "EOL_Date": row.get("EOL_Date"),
            "Product_Family": row.get("Product_Family"),
            "Lifecycle_Status": row.get("Lifecycle_Status"),
            "Validation_Start": first_validation_date,
            "Validation_Rows": len(pair_validation),
        })

    result = pd.DataFrame(results)

    if not result.empty:
        print("\n--- UNSEEN PAIR DETAILS ---")
        print(result.to_string(index=False))

        print("\n--- SKU-LEVEL HISTORY SUMMARY ---")
        summary = (
            result.groupby("SKU_ID")
            .agg(
                unseen_regions=("Unseen_Region", "count"),
                historical_rows=("Historical_SKU_Rows", "max"),
                historical_regions=("Historical_Region_Count", "max"),
            )
        )
        print(summary.to_string())

    output_path = (
        DATA_PROCESSED / "unseen_backtest_pairs.csv"
    )

    result.to_csv(output_path, index=False)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
