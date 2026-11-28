
"""Audit quarantined records and stockout data."""

import json
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED, REPORTS
)


def main():

    # 1. Load pipeline outputs
    quarantine = pd.read_csv(
        DATA_PROCESSED / "train_quarantine.csv",
        low_memory=False
    )

    clean = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    stockouts = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    REPORTS.mkdir(parents=True, exist_ok=True)

    print("\n========== QUARANTINE AUDIT ==========")

    # 2. Identify quarantine reasons
    flags = {
        "Invalid dates": quarantine["Date_Invalid_Flag"].astype(bool),
        "Out-of-scope dates": quarantine[
            "Date_Out_Of_Scope_Flag"
        ].astype(bool),
        "Missing SKU": quarantine["SKU_ID"].isna(),
        "Missing Region": quarantine["Region"].isna(),
        "Missing Units": quarantine["Units_Sold"].isna()
    }

    reason_counts = {}

    for reason, mask in flags.items():
        count = int(mask.sum())
        reason_counts[reason] = count
        print(f"{reason}: {count:,}")

    # 3. Investigate suspicious dates
    print("\n========== DATE INVESTIGATION ==========")

    out_scope = quarantine[
        quarantine["Date_Out_Of_Scope_Flag"].astype(bool)
    ].copy()

    if not out_scope.empty:

        out_scope["Parsed_Date"] = pd.to_datetime(
            out_scope["Date"], errors="coerce"
        )

        out_scope["Year_Matches"] = (
            pd.to_numeric(out_scope["Year"], errors="coerce")
            == out_scope["Parsed_Date"].dt.year
        )

        out_scope["Month_Matches"] = (
            pd.to_numeric(out_scope["Month"], errors="coerce")
            == out_scope["Parsed_Date"].dt.month
        )

        print(
            out_scope[
                [
                    "Record_ID",
                    "Date_Raw",
                    "Date",
                    "Year",
                    "Month",
                    "Year_Matches",
                    "Month_Matches"
                ]
            ].head(40).to_string(index=False)
        )

    # 4. Investigate missing sales quantities
    print("\n========== MISSING QUANTITY AUDIT ==========")

    missing_units = quarantine[
        quarantine["Units_Sold"].isna()
    ].copy()

    print("Missing quantity rows:", len(missing_units))

    print(
        missing_units[
            [
                "Record_ID",
                "Date_Raw",
                "SKU_ID",
                "Region",
                "Unit_Price_USD",
                "Revenue_USD"
            ]
        ].head(20).to_string(index=False)
    )

    # 5. Stockout key coverage
    print("\n========== STOCKOUT AUDIT ==========")

    keys = ["Date", "SKU_ID", "Region"]

    clean_keys = clean[keys].drop_duplicates()
    stock_keys = stockouts[keys].drop_duplicates()

    coverage = stock_keys.merge(
        clean_keys,
        on=keys,
        how="left",
        indicator=True
    )

    matched = int((coverage["_merge"] == "both").sum())
    unmatched = int((coverage["_merge"] == "left_only").sum())

    print("Stockout rows:", len(stockouts))
    print("Unique stockout keys:", len(stock_keys))
    print("Matching clean sales keys:", matched)
    print("Unmatched stockout keys:", unmatched)

    # 6. Validate stockout quantities
    quantity_columns = [
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct",
        "Stockout_Days"
    ]

    for col in quantity_columns:
        stockouts[col] = pd.to_numeric(
            stockouts[col], errors="coerce"
        )

    # This is an initial arithmetic check, not an assumption
    # that all stockout components must reconcile identically.
    stockouts["Demand_Difference"] = (
        stockouts["Requested_Units"]
        - stockouts["Shipped_Units"]
        - stockouts["Backordered_Units"]
        - stockouts["Lost_Units"]
    )

    exceptions = stockouts[
        stockouts["Demand_Difference"].abs() > 0.01
    ]

    print(
        "Potential demand reconciliation exceptions:",
        len(exceptions)
    )

    # 7. Save report
    report = {
        "clean_rows": int(len(clean)),
        "quarantine_rows": int(len(quarantine)),
        "quarantine_reasons_overlapping": reason_counts,
        "out_of_scope_rows": int(len(out_scope)),
        "missing_quantity_rows": int(len(missing_units)),
        "stockout_rows": int(len(stockouts)),
        "unique_stockout_keys": int(len(stock_keys)),
        "matched_stockout_keys": matched,
        "unmatched_stockout_keys": unmatched,
        "potential_demand_reconciliation_exceptions": int(
            len(exceptions)
        )
    }

    with open(
        REPORTS / "quarantine_stockout_audit.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=4)

    out_scope.to_csv(
        REPORTS / "out_of_scope_date_review.csv",
        index=False
    )

    missing_units.to_csv(
        REPORTS / "missing_quantity_review.csv",
        index=False
    )

    print("\n========== AUDIT SUMMARY ==========")
    print(json.dumps(report, indent=4))

    print("\nAudit reports saved successfully!")


if __name__ == "__main__":
    main()
