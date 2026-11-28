
import re
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, REPORTS


def normalize_sku(value, valid_skus):
    if pd.isna(value):
        return None

    value = str(value).strip().upper()
    match = re.fullmatch(r"([A-Z]+)[\s_-]*(\d+)", value)

    if not match:
        return None

    canonical = f"{match.group(1)}-{match.group(2).zfill(3)}"

    return canonical if canonical in valid_skus else None


def main():
    train = pd.read_csv(DATA_RAW / "train.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    valid_skus = set(master["SKU_ID"].astype(str).str.strip().str.upper())

    train["Source_Row"] = range(2, len(train) + 2)
    train["SKU_ID_Raw"] = train["SKU_ID"].astype(str)
    train["SKU_ID_Canonical"] = train["SKU_ID"].apply(
        lambda x: normalize_sku(x, valid_skus)
    )

    train["Date_Parsed"] = pd.to_datetime(
        train["Date"], errors="coerce"
    ).dt.to_period("M").dt.to_timestamp()

    train["Region_Normalized"] = (
        train["Region"].astype("string").str.strip()
    )

    keys = [
        "Date_Parsed",
        "SKU_ID_Canonical",
        "Region_Normalized"
    ]

    valid = train.dropna(subset=keys).copy()

    # Keep every original row belonging to a duplicated business key.
    duplicate_rows = valid[
        valid.duplicated(subset=keys, keep=False)
    ].copy()

    duplicate_rows["Collision_Group_Size"] = (
        duplicate_rows.groupby(keys)["Record_ID"].transform("size")
    )

    # Sort records together so each collision can be inspected.
    duplicate_rows = duplicate_rows.sort_values(
        keys + ["Load_Timestamp"]
    )

    columns = [
        "Source_Row",
        "Record_ID",
        "Date",
        "Date_Parsed",
        "SKU_ID_Raw",
        "SKU_ID_Canonical",
        "Region",
        "Region_Normalized",
        "Units_Sold",
        "Unit_Price_USD",
        "Revenue_USD",
        "Load_Timestamp",
        "Collision_Group_Size"
    ]

    columns = [c for c in columns if c in duplicate_rows.columns]

    duplicate_rows[columns].to_csv(
        REPORTS / "canonical_sku_collision_details.csv",
        index=False
    )

    # Summarize whether records in each collision are identical
    # or have different quantities, prices, and revenue.
    summary = (
        duplicate_rows.groupby(keys)
        .agg(
            source_records=("Record_ID", "size"),
            distinct_record_ids=("Record_ID", "nunique"),
            distinct_raw_skus=("SKU_ID_Raw", "nunique"),
            distinct_quantities=("Units_Sold", "nunique"),
            distinct_prices=("Unit_Price_USD", "nunique"),
            distinct_revenues=("Revenue_USD", "nunique")
        )
        .reset_index()
    )

    summary.to_csv(
        REPORTS / "canonical_sku_collision_summary.csv",
        index=False
    )

    print("\n========== COLLISION DETAIL AUDIT ==========")
    print("Duplicate business-key groups:", len(summary))
    print("Original rows involved:", len(duplicate_rows))

    print("\nCollision group size distribution:")
    print(summary["source_records"].value_counts().sort_index())

    print("\nDistinct raw SKU variants:")
    print(summary["distinct_raw_skus"].value_counts().sort_index())

    print("\nGroups with different quantities:")
    print((summary["distinct_quantities"] > 1).sum())

    print("\nGroups with different prices:")
    print((summary["distinct_prices"] > 1).sum())

    print("\nGroups with different revenues:")
    print((summary["distinct_revenues"] > 1).sum())

    print("\nFirst 20 collision groups:")
    print(summary.head(20).to_string(index=False))

    print("\nReports saved:")
    print(REPORTS / "canonical_sku_collision_details.csv")
    print(REPORTS / "canonical_sku_collision_summary.csv")


if __name__ == "__main__":
    main()

