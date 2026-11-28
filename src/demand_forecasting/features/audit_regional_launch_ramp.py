
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports"

# Backtest forecast origin.
AS_OF_DATE = pd.Timestamp("2025-10-01")

TARGET_SKUS = {
    "BSS-012": {
        "family": "Brake & Safety Systems",
        "size": "Standard 25",
        "powertrain": "Universal",
    },
    "ELA-017": {
        "family": "Electrical Assemblies",
        "size": "Large 45",
        "powertrain": "EV",
    },
    "PMP-019": {
        "family": "Precision Machined Parts",
        "size": "Industrial 100",
        "powertrain": "EV",
    },
    "THM-011": {
        "family": "Thermal Management",
        "size": "Compact 12",
        "powertrain": "EV",
    },
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        DATA_DIR / "train_modeling_base.parquet"
    )

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    # Only information available at the backtest origin.
    df = df[df["Date"] <= AS_OF_DATE].copy()

    # Do not use products that had not launched by the origin.
    df = df[df["Launch_Date"] <= AS_OF_DATE].copy()

    df["months_since_launch"] = (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )

    df = df[df["months_since_launch"] >= 0].copy()

    all_results = []

    for target_sku, attrs in TARGET_SKUS.items():
        print("\n" + "=" * 85)
        print(f"TARGET SKU: {target_sku}")
        print(f"AS-OF DATE: {AS_OF_DATE.date()}")
        print("=" * 85)

        family = df[
            (df["Product_Family"] == attrs["family"])
            & (df["SKU_ID"] != target_sku)
        ].copy()

        exact = family[
            (family["Size_Class"] == attrs["size"])
            & (
                family["Powertrain_Application"]
                == attrs["powertrain"]
            )
        ].copy()

        powertrain = family[
            family["Powertrain_Application"]
            == attrs["powertrain"]
        ].copy()

        cohorts = [
            ("EXACT_SIZE_POWERTRAIN", exact),
            ("SAME_POWERTRAIN", powertrain),
            ("SAME_FAMILY", family),
        ]

        print(
            "Available comparable SKUs:",
            {
                "exact": exact["SKU_ID"].nunique(),
                "same_powertrain": powertrain["SKU_ID"].nunique(),
                "same_family": family["SKU_ID"].nunique(),
            },
        )

        for cohort_name, cohort in cohorts:
            if cohort.empty:
                continue

            # First calculate one median per SKU, region and launch age.
            sku_region_age = (
                cohort.groupby(
                    [
                        "SKU_ID",
                        "Region",
                        "months_since_launch",
                    ],
                    observed=True,
                )["Units_Sold"]
                .median()
                .reset_index()
            )

            # Then summarize across comparable SKUs in each region.
            regional_curve = (
                sku_region_age.groupby(
                    ["Region", "months_since_launch"],
                    observed=True,
                )["Units_Sold"]
                .agg(
                    sku_count="count",
                    median_units="median",
                    mean_units="mean",
                    p25=lambda x: x.quantile(0.25),
                    p75=lambda x: x.quantile(0.75),
                )
                .reset_index()
            )

            regional_curve["Target_SKU"] = target_sku
            regional_curve["Cohort"] = cohort_name

            all_results.append(regional_curve)

            print(f"\n--- {cohort_name} ---")

            for region in sorted(regional_curve["Region"].unique()):
                region_data = regional_curve[
                    regional_curve["Region"] == region
                ]

                selected_ages = region_data[
                    region_data["months_since_launch"].isin(
                        [0, 1, 2, 3, 6, 12]
                    )
                ]

                print(f"\nRegion: {region}")
                print(
                    selected_ages[
                        [
                            "months_since_launch",
                            "sku_count",
                            "median_units",
                            "p25",
                            "p75",
                        ]
                    ].to_string(index=False)
                )

    if not all_results:
        raise RuntimeError("No comparable launch-ramp data was generated.")

    final = pd.concat(all_results, ignore_index=True)

    output_path = OUTPUT_DIR / "regional_launch_ramp_asof_2025_10.csv"
    final.to_csv(output_path, index=False)

    print("\n" + "=" * 85)
    print("REGIONAL LAUNCH-RAMP AUDIT COMPLETED")
    print(f"Rows: {len(final):,}")
    print(f"Saved: {output_path}")
    print("=" * 85)


if __name__ == "__main__":
    main()
