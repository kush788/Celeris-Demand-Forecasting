
import re
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS,
)


def sku_key(value):
    if pd.isna(value):
        return None

    value = str(value).strip().upper()
    match = re.fullmatch(r"([A-Z]+)[\s_-]*(\d+)", value)

    if not match:
        return None

    prefix, number = match.groups()
    return f"{prefix}-{int(number):03d}"


def main():
    input_path = (
        DATA_PROCESSED / "train_cleaned_region_normalized.parquet"
    )
    master_path = DATA_RAW / "sku_master.csv"

    output_path = (
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    sales = pd.read_parquet(input_path)
    master = pd.read_csv(master_path)

    # Build authoritative SKU lookup from the master file
    master["SKU_Key"] = master["SKU_ID"].apply(sku_key)

    if master["SKU_Key"].isna().any():
        raise ValueError("Some master SKU identifiers could not be parsed.")

    if master["SKU_Key"].duplicated().any():
        raise ValueError("Duplicate canonical SKU keys in SKU master.")

    sku_lookup = dict(zip(master["SKU_Key"], master["SKU_ID"]))

    # Preserve original SKU identifiers
    sales["SKU_ID_Raw"] = sales["SKU_ID"].copy()

    # Normalize SKU identifiers
    sales["SKU_Key"] = sales["SKU_ID"].apply(sku_key)
    sales["SKU_ID"] = sales["SKU_Key"].map(sku_lookup)

    unmapped = sales[sales["SKU_ID"].isna()]

    if not unmapped.empty:
        raise ValueError(
            f"Found {len(unmapped)} rows with unmapped SKUs."
        )

    # Validate region values
    expected_regions = {
        "India",
        "Asia Pacific",
        "Europe",
        "Latin America",
        "Middle East & Africa",
        "North America",
    }

    actual_regions = set(sales["Region"].dropna().unique())

    if actual_regions != expected_regions:
        raise ValueError(
            f"Unexpected region values: {actual_regions}"
        )

    # Detect duplicate monthly business keys AFTER normalization
    key_columns = ["Date", "SKU_ID", "Region"]

    duplicate_mask = sales.duplicated(
        subset=key_columns,
        keep=False,
    )

    collisions = sales.loc[duplicate_mask].copy()

    collision_summary = (
        collisions.groupby(key_columns)
        .agg(
            row_count=("SKU_ID", "size"),
            raw_sku_variants=("SKU_ID_Raw", "nunique"),
            units_min=("Units_Sold", "min"),
            units_max=("Units_Sold", "max"),
            revenue_min=("Revenue_USD", "min"),
            revenue_max=("Revenue_USD", "max"),
        )
        .reset_index()
        .sort_values("row_count", ascending=False)
    )

    # Save candidate and audit outputs without aggregating collisions
    sales.drop(columns=["SKU_Key"], inplace=True)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    sales.to_parquet(output_path, index=False)

    collision_summary.to_csv(
        REPORTS / "sku_normalization_collisions.csv",
        index=False,
    )

    # Alias mapping report
    alias_report = (
        sales.groupby(["SKU_ID_Raw", "SKU_ID"])
        .size()
        .reset_index(name="records")
        .sort_values(["SKU_ID", "records"], ascending=[True, False])
    )

    alias_report.to_csv(
        REPORTS / "sku_normalization_alias_report.csv",
        index=False,
    )

    print("\n========== STANDARDIZED DATASET ==========")
    print("Training rows:", len(sales))
    print("Unique canonical SKUs:", sales["SKU_ID"].nunique())
    print("Unique canonical regions:", sales["Region"].nunique())
    print("Original SKU labels:", sales["SKU_ID_Raw"].nunique())

    print("\nSKU mapping successful:",
          sales["SKU_ID"].notna().all())

    print("Region mapping successful:",
          sales["Region"].notna().all())

    print("\n========== BUSINESS KEY COLLISION AUDIT ==========")
    print("Duplicate rows:", len(collisions))
    print("Duplicate business-key groups:", len(collision_summary))

    print("\nCollision group-size distribution:")
    if not collision_summary.empty:
        print(
            collision_summary["row_count"]
            .value_counts()
            .sort_index()
            .to_string()
        )
        print("\nSample collisions:")
        print(collision_summary.head(15).to_string(index=False))
    else:
        print("No duplicate business keys found.")

    print("\nSaved candidate dataset:")
    print(output_path)

    print("\nSaved collision report:")
    print(REPORTS / "sku_normalization_collisions.csv")

    print("\nSaved alias report:")
    print(REPORTS / "sku_normalization_alias_report.csv")


if __name__ == "__main__":
    main()
