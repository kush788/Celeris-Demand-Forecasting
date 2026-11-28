
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports"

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

    # Calculate product age in calendar months.
    df["months_since_launch"] = (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )

    # Keep only records from launch month onward.
    df = df[df["months_since_launch"] >= 0].copy()

    results = []

    for target_sku, attrs in TARGET_SKUS.items():
        print("\n" + "=" * 75)
        print(f"TARGET SKU: {target_sku}")
        print("=" * 75)

        # Comparable products must match the target's family.
        family = df[
            (df["Product_Family"] == attrs["family"])
            & (df["SKU_ID"] != target_sku)
        ].copy()

        # First inspect exact attribute matches.
        exact = family[
            (family["Size_Class"] == attrs["size"])
            & (
                family["Powertrain_Application"]
                == attrs["powertrain"]
            )
        ].copy()

        # Then inspect same-family, same-powertrain products.
        powertrain = family[
            family["Powertrain_Application"]
            == attrs["powertrain"]
        ].copy()

        print(f"Same-family SKUs: {family['SKU_ID'].nunique()}")
        print(f"Exact size + powertrain SKUs: {exact['SKU_ID'].nunique()}")
        print(f"Same-powertrain SKUs: {powertrain['SKU_ID'].nunique()}")

        cohorts = [
            ("EXACT_SIZE_POWERTRAIN", exact),
            ("SAME_POWERTRAIN", powertrain),
            ("SAME_FAMILY", family),
        ]

        for cohort_name, cohort in cohorts:
            if cohort.empty:
                continue

            # First aggregate monthly demand per comparable SKU.
            sku_age = (
                cohort.groupby(
                    ["SKU_ID", "months_since_launch"],
                    observed=True
                )["Units_Sold"]
                .median()
                .reset_index()
            )

            # Summarize the launch ramp by product age.
            summary = (
                sku_age.groupby("months_since_launch")["Units_Sold"]
                .agg(
                    sku_count="count",
                    median_units="median",
                    mean_units="mean",
                    p25=lambda x: x.quantile(0.25),
                    p75=lambda x: x.quantile(0.75),
                )
                .reset_index()
            )

            summary["Target_SKU"] = target_sku
            summary["Cohort"] = cohort_name

            results.append(summary)

            print(f"\n--- {cohort_name} ---")
            print(
                summary.head(24).to_string(index=False)
            )

    if results:
        final = pd.concat(results, ignore_index=True)

        output_path = OUTPUT_DIR / "launch_ramp_audit.csv"
        final.to_csv(output_path, index=False)

        print("\n" + "=" * 75)
        print("LAUNCH RAMP AUDIT SAVED")
        print(output_path)
        print("=" * 75)


if __name__ == "__main__":
    main()
