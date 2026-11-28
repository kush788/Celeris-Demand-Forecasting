"""Conservative, auditable cleaning for Celeris training data.

Run from the project root:
    python -m demand_forecasting.cleaning.run_cleaning
"""
from __future__ import annotations

import json
import re
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, DATA_PROCESSED, REPORTS

HIST_START = pd.Period("2019-01", freq="M")
HIST_END = pd.Period("2026-10", freq="M")
KEYS = ["Date", "SKU_ID", "Region"]


def parse_month(value):
    """Parse monthly date variants to the first day of the month."""
    if pd.isna(value):
        return pd.NaT

    s = str(value).strip()
    if not s:
        return pd.NaT

    # Year-first: YYYY-MM, YYYY/MM, YYYY-MM-DD, YYYY/MM/DD
    match = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?", s)
    if match:
        year, month = map(int, match.groups())
        return pd.Timestamp(year, month, 1) if 1 <= month <= 12 else pd.NaT

    # Month-first: MM-YYYY or MM/YYYY
    match = re.fullmatch(r"(\d{1,2})[-/](\d{4})", s)
    if match:
        month, year = map(int, match.groups())
        return pd.Timestamp(year, month, 1) if 1 <= month <= 12 else pd.NaT

    for fmt in ("%b %Y", "%b-%Y", "%B %Y", "%B-%Y"):
        try:
            return pd.to_datetime(s, format=fmt).to_period("M").to_timestamp()
        except (ValueError, TypeError):
            continue

    try:
        return pd.to_datetime(s, errors="raise").to_period("M").to_timestamp()
    except (ValueError, TypeError):
        return pd.NaT


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA})


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_RAW / "train.csv", low_memory=False)
    sku = pd.read_csv(DATA_RAW / "sku_master.csv", low_memory=False)
    stockouts = pd.read_csv(DATA_RAW / "inventory_stockouts.csv", low_memory=False)

    original_rows = len(train)

    # Preserve raw date values for audit, then normalize.
    train["Date_Raw"] = train["Date"].copy()
    train["Date"] = train["Date"].map(parse_month)
    train["Load_Timestamp"] = pd.to_datetime(
        train["Load_Timestamp"], errors="coerce"
    )

    # Normalize strings without inventing missing values.
    text_columns = [
        "SKU_ID", "Product_Family", "Business_Unit",
        "SKU_Description", "Customer_Name", "Sales_Channel", "Region"
    ]
    for col in text_columns:
        train[col] = normalize_text(train[col])

    train["SKU_ID"] = train["SKU_ID"].str.upper()
    sku["SKU_ID"] = normalize_text(sku["SKU_ID"]).str.upper()

    # Keep the latest loaded row for each repeated Record_ID.
    duplicate_rows_removed = int(train["Record_ID"].duplicated().sum())
    duplicate_ids = int(train["Record_ID"].duplicated().sum())
    train = (
        train.sort_values(["Record_ID", "Load_Timestamp"], kind="stable")
        .drop_duplicates("Record_ID", keep="last")
        .copy()
    )

    # Fill missing descriptive attributes only from a unique SKU master record.
    master_columns = [
        "SKU_ID", "Product_Family", "Business_Unit", "SKU_Description"
    ]
    master = sku[master_columns].drop_duplicates("SKU_ID")
    train = train.merge(
        master, on="SKU_ID", how="left",
        suffixes=("", "_master"), validate="many_to_one"
    )

    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        master_col = f"{col}_master"
        train[col] = train[col].fillna(train[master_col])
        train.drop(columns=master_col, inplace=True)

    # Parse numeric columns.
    for col in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        train[col] = pd.to_numeric(train[col], errors="coerce")

    missing_units_before = int(train["Units_Sold"].isna().sum())

    # Recover quantity only if Revenue / Price is a near-integer.
    infer_mask = (
        train["Units_Sold"].isna()
        & train["Revenue_USD"].notna()
        & train["Unit_Price_USD"].notna()
        & train["Unit_Price_USD"].ne(0)
    )
    implied_units = (
        train.loc[infer_mask, "Revenue_USD"]
        / train.loc[infer_mask, "Unit_Price_USD"]
    )
    near_integer = np.isclose(
        implied_units, np.round(implied_units), atol=0.02
    )
    inferred_index = implied_units.index[near_integer]
    train.loc[inferred_index, "Units_Sold"] = np.round(
        implied_units.loc[inferred_index]
    )

    # Recalculate revenue only when quantity and price are known.
    revenue_missing_before = int(train["Revenue_USD"].isna().sum())
    revenue_mask = (
        train["Revenue_USD"].isna()
        & train["Units_Sold"].notna()
        & train["Unit_Price_USD"].notna()
    )
    train.loc[revenue_mask, "Revenue_USD"] = (
        train.loc[revenue_mask, "Units_Sold"]
        * train.loc[revenue_mask, "Unit_Price_USD"]
    ).round(2)

    # Add explicit flags so data issues remain traceable.
    train["Date_Invalid_Flag"] = train["Date"].isna()
    train["Date_Out_Of_Scope_Flag"] = (
        train["Date"].notna()
        & (
            (train["Date"].dt.to_period("M") < HIST_START)
            | (train["Date"].dt.to_period("M") > HIST_END)
        )
    )
    train["Region_Missing_Flag"] = train["Region"].isna()
    train["Units_Missing_Flag"] = train["Units_Sold"].isna()

    invalid_date = train["Date"].isna()
    out_of_scope = train["Date_Out_Of_Scope_Flag"]
    missing_key = train[KEYS].isna().any(axis=1)
    missing_target = train["Units_Sold"].isna()

    # Quarantine uncertain rows; do not silently delete or turn them into zero.
    quarantine_mask = invalid_date | out_of_scope | missing_key | missing_target
    quarantine = train.loc[quarantine_mask].copy()
    clean = train.loc[~quarantine_mask].copy()

    # Normalize stockout keys. Demand reconstruction is a separate stage.
    stockouts["Date"] = stockouts["Date"].map(parse_month)
    stockouts["SKU_ID"] = normalize_text(stockouts["SKU_ID"]).str.upper()
    stockouts["Region"] = normalize_text(stockouts["Region"])

    clean.to_parquet(DATA_PROCESSED / "train_cleaned.parquet", index=False)
    quarantine.to_csv(DATA_PROCESSED / "train_quarantine.csv", index=False)
    stockouts.to_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet", index=False
    )

    report = {
        "input_rows": int(original_rows),
        "rows_after_record_id_deduplication": int(len(train)),
        "duplicate_record_id_rows_removed": duplicate_rows_removed,
        "missing_units_before_inference": missing_units_before,
        "units_inferred_from_revenue_and_price": int(len(inferred_index)),
        "missing_units_after_inference": int(train["Units_Sold"].isna().sum()),
        "missing_revenue_before_recalculation": revenue_missing_before,
        "revenue_values_recalculated": int(revenue_mask.sum()),
        "invalid_dates": int(invalid_date.sum()),
        "out_of_scope_dates": int(out_of_scope.sum()),
        "rows_with_missing_business_key": int(missing_key.sum()),
        "rows_with_missing_target": int(missing_target.sum()),
        "clean_rows": int(len(clean)),
        "quarantined_rows": int(len(quarantine)),
        "duplicate_date_sku_region_keys_in_clean": int(
            clean.duplicated(KEYS).sum()
        ),
        "duplicate_stockout_keys": int(stockouts.duplicated(KEYS).sum()),
        "notes": [
            "Invalid and out-of-scope dates are quarantined for review.",
            "Missing regions are not guessed.",
            "Missing units are inferred only from near-integer Revenue / Price.",
            "Stockout demand reconstruction is a separate next stage."
        ]
    }

    (REPORTS / "cleaning_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nCLEANING COMPLETED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
