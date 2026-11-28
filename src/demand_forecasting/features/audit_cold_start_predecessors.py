
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED


def main():
    df = pd.read_parquet(
        DATA_PROCESSED / "train_modeling_base.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    new_skus = ["BSS-012", "ELA-017", "PMP-019", "THM-011"]

    print("\n========== COLD-START PREDECESSOR AUDIT ==========")

    results = []

    for sku in new_skus:
        sku_rows = df[df["SKU_ID"] == sku]

        if sku_rows.empty:
            print(f"\n{sku}: No rows found")
            continue

        metadata = sku_rows.iloc[0]

        predecessor = metadata.get("Replaces_SKU")
        launch_date = metadata["Launch_Date"]

        print(f"\n{'=' * 65}")
        print("New SKU:", sku)
        print("Product family:", metadata["Product_Family"])
        print("Launch date:", launch_date)
        print("Predecessor:", predecessor)

        if pd.isna(predecessor) or not str(predecessor).strip():
            print("No predecessor specified.")
            continue

        predecessor = str(predecessor).strip()

        # Only use information available before the new SKU launches.
        prior = df[
            (df["SKU_ID"] == predecessor)
            & (df["Date"] < launch_date)
        ].copy()

        print("Pre-launch predecessor rows:", len(prior))

        if prior.empty:
            print("No historical predecessor data.")
            continue

        print(
            "Predecessor history:",
            prior["Date"].min(),
            "to",
            prior["Date"].max(),
        )

        regional = (
            prior.groupby("Region")
            .agg(
                observations=("Units_Sold", "count"),
                mean_units=("Units_Sold", "mean"),
                median_units=("Units_Sold", "median"),
                latest_units=("Units_Sold", "last"),
            )
            .reset_index()
        )

        print("\nPredecessor demand by region:")
        print(regional.to_string(index=False))

        # Examine the most recent 3, 6 and 12 available months
        # separately for each region.
        print("\nRecent predecessor demand:")

        for region, group in prior.groupby("Region"):
            group = group.sort_values("Date")

            print(
                f"\n{region}:",
                f"latest={group['Units_Sold'].iloc[-1]:.2f}",
                f"mean_3={group['Units_Sold'].tail(3).mean():.2f}",
                f"mean_6={group['Units_Sold'].tail(6).mean():.2f}",
                f"mean_12={group['Units_Sold'].tail(12).mean():.2f}",
            )

        results.append({
            "New_SKU": sku,
            "Predecessor_SKU": predecessor,
            "Launch_Date": launch_date,
            "Predecessor_Historical_Rows": len(prior),
            "Predecessor_Regions": prior["Region"].nunique(),
            "Predecessor_Mean_Units": prior["Units_Sold"].mean(),
        })

    report = pd.DataFrame(results)

    output_path = (
        DATA_PROCESSED / "cold_start_predecessor_audit.csv"
    )

    report.to_csv(output_path, index=False)

    print("\n========== SUMMARY ==========")
    if not report.empty:
        print(report.to_string(index=False))

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
