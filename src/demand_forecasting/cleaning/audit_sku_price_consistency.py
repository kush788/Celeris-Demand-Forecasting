
import re
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, REPORTS


def normalize_sku(value, valid_skus):

    if pd.isna(value):
        return None

    value = str(value).strip().upper()

    # Accept hyphens, underscores and spaces as separators.
    match = re.fullmatch(r"([A-Z]+)[\s_-]*(\d+)", value)

    if not match:
        return None

    prefix, number = match.groups()

    # SKU master uses three-digit numeric suffixes.
    candidate = f"{prefix}-{number.zfill(3)}"

    return candidate if candidate in valid_skus else None


def main():

    sales = pd.read_csv(DATA_RAW / "train.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    valid_skus = set(
        master["SKU_ID"].astype(str).str.strip().str.upper()
    )

    sales["SKU_ID_Raw"] = sales["SKU_ID"]

    sales["SKU_ID_Canonical"] = sales["SKU_ID"].apply(
        lambda x: normalize_sku(x, valid_skus)
    )

    print("\n========== SKU NORMALIZATION ==========")

    print("Raw records:", len(sales))

    print(
        "Successfully mapped:",
        sales["SKU_ID_Canonical"].notna().sum()
    )

    print(
        "Unmapped:",
        sales["SKU_ID_Canonical"].isna().sum()
    )

    print("\nMost common raw SKU variants:")

    print(
        sales.groupby(
            ["SKU_ID_Raw", "SKU_ID_Canonical"],
            dropna=False
        )
        .size()
        .reset_index(name="records")
        .sort_values("records", ascending=False)
        .head(30)
        .to_string(index=False)
    )

    # -------------------------------------------------
    # PRICE AND REVENUE RATIOS
    # -------------------------------------------------

    sales["Units_Sold"] = pd.to_numeric(
        sales["Units_Sold"], errors="coerce"
    )

    sales["Unit_Price_USD"] = pd.to_numeric(
        sales["Unit_Price_USD"], errors="coerce"
    )

    sales["Revenue_USD"] = pd.to_numeric(
        sales["Revenue_USD"], errors="coerce"
    )

    sales["Expected_Revenue"] = (
        sales["Units_Sold"] * sales["Unit_Price_USD"]
    )

    valid = sales[
        sales["SKU_ID_Canonical"].notna()
        & sales["Units_Sold"].notna()
        & sales["Unit_Price_USD"].notna()
        & sales["Revenue_USD"].notna()
        & (sales["Expected_Revenue"] != 0)
    ].copy()

    valid["Revenue_Ratio"] = (
        valid["Revenue_USD"] / valid["Expected_Revenue"]
    )

    valid["Ratio_Category"] = np.select(
        [
            np.isclose(valid["Revenue_Ratio"], 1, rtol=0.001),
            np.isclose(valid["Revenue_Ratio"], 0.01, rtol=0.001),
            np.isclose(valid["Revenue_Ratio"], 10, rtol=0.001),
            np.isclose(valid["Revenue_Ratio"], 0.1, rtol=0.001),
            np.isclose(valid["Revenue_Ratio"], -1, rtol=0.001)
        ],
        [
            "MATCH",
            "PRICE_SCALE_100X_HIGH",
            "PRICE_SCALE_10X_LOW",
            "PRICE_SCALE_10X_HIGH",
            "NEGATIVE_ADJUSTMENT"
        ],
        default="OTHER_MISMATCH"
    )

    print("\n========== RATIO CATEGORIES ==========")

    print(
        valid["Ratio_Category"]
        .value_counts()
        .to_string()
    )

    # -------------------------------------------------
    # PRICE CONSISTENCY BY CANONICAL SKU
    # -------------------------------------------------

    price_summary = (
        valid.groupby("SKU_ID_Canonical")
        .agg(
            records=("Unit_Price_USD", "size"),
            median_price=("Unit_Price_USD", "median"),
            min_price=("Unit_Price_USD", "min"),
            max_price=("Unit_Price_USD", "max"),
            median_revenue_ratio=("Revenue_Ratio", "median"),
            distinct_prices=("Unit_Price_USD", "nunique")
        )
        .sort_values("max_price", ascending=False)
    )

    print("\n========== CANONICAL SKU PRICE SUMMARY ==========")

    print(price_summary.head(30).to_string())

    # -------------------------------------------------
    # BUSINESS KEY COLLISIONS AFTER SKU NORMALIZATION
    # -------------------------------------------------

    valid["Date_Parsed"] = pd.to_datetime(
        valid["Date"], errors="coerce"
    )

    valid["Region_Normalized"] = (
        valid["Region"].astype(str).str.strip()
    )

    business_key_counts = (
        valid.groupby(
            [
                "Date_Parsed",
                "SKU_ID_Canonical",
                "Region_Normalized"
            ]
        )
        .size()
        .reset_index(name="records")
    )

    collisions = business_key_counts[
        business_key_counts["records"] > 1
    ]

    print("\nDuplicate business keys after SKU normalization:")
    print(len(collisions))

    # -------------------------------------------------
    # SAVE REPORTS
    # -------------------------------------------------

    REPORTS.mkdir(parents=True, exist_ok=True)

    sales.to_csv(
        REPORTS / "sku_normalization_audit.csv",
        index=False
    )

    valid.to_csv(
        REPORTS / "canonical_sku_price_ratios.csv",
        index=False
    )

    price_summary.to_csv(
        REPORTS / "canonical_sku_price_summary.csv"
    )

    collisions.to_csv(
        REPORTS / "canonical_sku_key_collisions.csv",
        index=False
    )

    print("\nReports saved in:", REPORTS)


if __name__ == "__main__":
    main()
