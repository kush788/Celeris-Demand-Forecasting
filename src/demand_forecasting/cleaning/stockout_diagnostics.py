
import pandas as pd
import numpy as np

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS
)


def main():

    clean = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    quarantine = pd.read_csv(
        DATA_PROCESSED / "train_quarantine.csv"
    )

    stockouts = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    keys = ["Date", "SKU_ID", "Region"]

    print("\n========== STOCKOUT DIAGNOSTICS ==========")

    # 1. Inspect arithmetic relationships
    numeric = [
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct"
    ]

    for col in numeric:
        stockouts[col] = pd.to_numeric(
            stockouts[col], errors="coerce"
        )

    requested = stockouts["Requested_Units"]
    carried = stockouts["Carried_In_Units"]
    shipped = stockouts["Shipped_Units"]
    backordered = stockouts["Backordered_Units"]
    lost = stockouts["Lost_Units"]

    # Test alternative accounting relationships.
    stockouts["Residual_1"] = (
        requested - shipped - backordered - lost
    )

    stockouts["Residual_2"] = (
        requested + carried - shipped - backordered - lost
    )

    stockouts["Residual_3"] = (
        requested - carried - shipped - backordered - lost
    )

    print("\nArithmetic reconciliation:")

    for col in [
        "Residual_1",
        "Residual_2",
        "Residual_3"
    ]:
        exceptions = int(
            stockouts[col].abs().gt(0.01).sum()
        )

        print(
            f"{col}: {exceptions:,} exceptions"
        )

    # 2. Inspect fill rate
    stockouts["Calculated_Fill_Rate"] = np.where(
        requested > 0,
        shipped / requested * 100,
        np.nan
    )

    stockouts["Fill_Rate_Difference"] = (
        stockouts["Fill_Rate_Pct"]
        - stockouts["Calculated_Fill_Rate"]
    )

    fill_rate_exceptions = stockouts[
        stockouts["Fill_Rate_Difference"].abs().gt(1)
    ]

    print(
        "\nFill rate discrepancies:",
        len(fill_rate_exceptions)
    )

    # 3. Compare stockout keys with quarantined rows
    quarantine["Date"] = pd.to_datetime(
        quarantine["Date"], errors="coerce"
    )

    quarantine["SKU_ID"] = (
        quarantine["SKU_ID"].astype("string").str.upper()
    )

    quarantine["Region"] = (
        quarantine["Region"].astype("string").str.strip()
    )

    q_keys = quarantine[keys].dropna().drop_duplicates()

    clean_keys = clean[keys].drop_duplicates()

    stock_keys = stockouts[keys].drop_duplicates()

    unmatched = stock_keys.merge(
        clean_keys,
        on=keys,
        how="left",
        indicator=True
    )

    unmatched = unmatched[
        unmatched["_merge"] == "left_only"
    ].drop(columns="_merge")

    unmatched_analysis = unmatched.merge(
        q_keys.assign(Found_In_Quarantine=True),
        on=keys,
        how="left"
    )

    found_quarantine = int(
        unmatched_analysis["Found_In_Quarantine"].notna().sum()
    )

    print("\nUnmatched stockout key investigation:")
    print("Total unmatched:", len(unmatched))
    print("Found in quarantine:", found_quarantine)
    print("Not found in clean or quarantine:", len(unmatched) - found_quarantine)

    # 4. Check whether missing quantities can be recovered
    # from stockout records.
    missing_units = quarantine[
        quarantine["Units_Sold"].isna()
    ].copy()

    missing_units["Date"] = pd.to_datetime(
        missing_units["Date"], errors="coerce"
    )

    missing_units["SKU_ID"] = (
        missing_units["SKU_ID"].astype("string").str.upper()
    )

    missing_units["Region"] = (
        missing_units["Region"].astype("string").str.strip()
    )

    recoverable_keys = missing_units.dropna(
        subset=keys
    )

    matched_missing = recoverable_keys.merge(
        stockouts,
        on=keys,
        how="left",
        indicator=True,
        suffixes=("", "_stockout")
    )

    matched_count = int(
        (matched_missing["_merge"] == "both").sum()
    )

    print("\nMissing quantity investigation:")
    print("Missing quantity rows:", len(missing_units))
    print("Rows with complete keys:", len(recoverable_keys))
    print("Matching stockout records:", matched_count)

    # 5. Save diagnostic outputs
    REPORTS.mkdir(parents=True, exist_ok=True)

    stockouts.to_csv(
        REPORTS / "stockout_reconciliation_details.csv",
        index=False
    )

    unmatched_analysis.to_csv(
        REPORTS / "unmatched_stockout_review.csv",
        index=False
    )

    matched_missing.to_csv(
        REPORTS / "missing_units_stockout_matches.csv",
        index=False
    )

    print("\nDiagnostic reports saved successfully.")


if __name__ == "__main__":
    main()
