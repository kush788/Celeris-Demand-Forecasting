import re
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW, REPORTS


def normalize_sku(value):
    """Normalize punctuation and leading zeros for SKU matching."""
    if pd.isna(value):
        return pd.NA

    compact = re.sub(r"[^A-Z0-9]", "", str(value).upper())

    match = re.fullmatch(r"([A-Z]+)0*(\d+)", compact)

    if match:
        return f"{match.group(1)}{int(match.group(2))}"

    return compact


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading datasets...")

clean = pd.read_parquet(
    DATA_PROCESSED / "train_cleaned.parquet"
)

raw = pd.read_csv(
    DATA_RAW / "train.csv",
    dtype={"Record_ID": str}
)

master = pd.read_csv(
    DATA_RAW / "sku_master.csv",
    dtype=str
)

print("Cleaned rows:", len(clean))
print("Raw rows:", len(raw))
print("Master SKUs:", len(master))


# ============================================================
# 2. CHECK MASTER SKU NORMALIZATION COLLISIONS
# ============================================================

master["SKU_KEY"] = master["SKU_ID"].map(normalize_sku)

collisions = (
    master.groupby("SKU_KEY")["SKU_ID"]
    .nunique()
)

collisions = collisions[collisions > 1]

if not collisions.empty:
    print("\nERROR: Ambiguous SKU normalization detected.")

    for key in collisions.index:
        print(
            key,
            "->",
            master.loc[
                master["SKU_KEY"] == key, "SKU_ID"
            ].tolist()
        )

    raise ValueError(
        "Resolve master SKU collisions before building the report."
    )

master_lookup = (
    master.drop_duplicates("SKU_KEY")
    .set_index("SKU_KEY")["SKU_ID"]
    .to_dict()
)

print("Master SKU normalization collisions: 0")


# ============================================================
# 3. NORMALIZE SKU AND REGION MATCHING KEYS
# ============================================================

for frame in [clean, raw]:
    frame["SKU_KEY"] = frame["SKU_ID"].map(normalize_sku)

region_map = {
    "apac": "Asia Pacific",
    "asia pacific": "Asia Pacific",
    "eu": "Europe",
    "europe": "Europe",
    "india": "India",
    "latam": "Latin America",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "n. america": "North America",
    "north america": "North America",
    "me&a": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "middle east & africa": "Middle East & Africa",
}

for frame in [clean, raw]:
    region_text = (
        frame["Region"].astype(str).str.strip()
    )

    frame["Region_Group"] = (
        region_text.str.lower()
        .map(region_map)
        .fillna(region_text)
    )


# ============================================================
# 4. CALCULATE IMPLIED UNITS AND RATIOS
# ============================================================

clean["Implied_Units"] = (
    clean["Revenue_USD"]
    / clean["Unit_Price_USD"].replace(0, np.nan)
)

clean["Ratio"] = (
    clean["Units_Sold"] / clean["Implied_Units"]
)

is_10x = np.isclose(
    clean["Ratio"], 10,
    rtol=0.00001,
    atol=0.0001
)

anomalies = clean.loc[is_10x].copy()

print("\n10X anomaly records:", len(anomalies))


# ============================================================
# 5. BUILD NORMAL SKU-REGION BASELINE
# ============================================================

is_100x = np.isclose(
    clean["Ratio"], 100,
    rtol=0.00001,
    atol=0.0001
)

is_10x_all = np.isclose(
    clean["Ratio"], 10,
    rtol=0.00001,
    atol=0.0001
)

is_01x = np.isclose(
    clean["Ratio"], 0.1,
    rtol=0.00001,
    atol=0.0001
)

normal = clean[
    clean["Units_Sold"].gt(0)
    & clean["Implied_Units"].gt(0)
    & ~is_100x
    & ~is_10x_all
    & ~is_01x
].copy()

baseline = (
    normal.groupby(["SKU_KEY", "Region_Group"])
    .agg(
        normal_records=("Units_Sold", "size"),
        regional_median=("Units_Sold", "median"),
        regional_min=("Units_Sold", "min"),
        regional_max=("Units_Sold", "max")
    )
    .reset_index()
)

review = anomalies.merge(
    baseline,
    on=["SKU_KEY", "Region_Group"],
    how="left",
    validate="many_to_one"
)

review["Master_SKU_ID"] = (
    review["SKU_KEY"].map(master_lookup)
)

print(
    "Records with regional baseline:",
    review["regional_median"].notna().sum()
)

print(
    "Records without regional baseline:",
    review["regional_median"].isna().sum()
)


# ============================================================
# 6. COMPARE RECORDED AND IMPLIED QUANTITIES
# ============================================================

review["Recorded_Error"] = (
    review["Units_Sold"] - review["regional_median"]
).abs()

review["Implied_Error"] = (
    review["Implied_Units"] - review["regional_median"]
).abs()

review["Implied_Closer"] = (
    review["Implied_Error"] < review["Recorded_Error"]
)


# ============================================================
# 7. PREPARE RAW SOURCE REFERENCE
# ============================================================

print("\nPreparing raw source reference...")

raw["Load_Timestamp"] = pd.to_datetime(
    raw["Load_Timestamp"],
    errors="coerce"
)

raw_reference = (
    raw.sort_values(
        "Load_Timestamp",
        na_position="first"
    )
    .drop_duplicates(
        subset=["Record_ID"],
        keep="last"
    )
    [[
        "Record_ID",
        "Units_Sold",
        "Unit_Price_USD",
        "Revenue_USD",
        "Customer_Name",
        "Sales_Channel",
        "Load_Timestamp"
    ]]
    .rename(columns={
        "Units_Sold": "Raw_Units_Sold",
        "Unit_Price_USD": "Raw_Unit_Price",
        "Revenue_USD": "Raw_Revenue",
        "Customer_Name": "Raw_Customer_Name",
        "Sales_Channel": "Raw_Sales_Channel",
        "Load_Timestamp": "Raw_Load_Timestamp"
    })
)

clean_record_ids = review["Record_ID"].astype(str)
review["Record_ID"] = clean_record_ids
raw_reference["Record_ID"] = (
    raw_reference["Record_ID"].astype(str)
)

review = review.merge(
    raw_reference,
    on="Record_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nRaw source match status:")
print(review["_merge"].value_counts().to_string())

review.drop(columns=["_merge"], inplace=True)


# ============================================================
# 8. CLASSIFY RECORDS FOR MANUAL REVIEW
# ============================================================

review["Review_Category"] = np.select(
    [
        review["normal_records"].isna(),

        review["normal_records"].lt(12),

        (
            review["normal_records"].notna()
            & (review["normal_records"] >= 12)
            & ~review["Implied_Closer"]
        )
    ],
    [
        "NO_BASELINE",
        "LIMITED_BASELINE",
        "RECORDED_QUANTITY_CLOSER"
    ],
    default="IMPLIED_QUANTITY_CLOSER"
)


# ============================================================
# 9. SELECT FINAL REPORT COLUMNS
# ============================================================

columns = [
    "Record_ID",
    "Date",
    "SKU_ID",
    "Master_SKU_ID",
    "Product_Family",
    "Region_Group",

    "Raw_Customer_Name",
    "Raw_Sales_Channel",

    "Raw_Units_Sold",
    "Raw_Unit_Price",
    "Raw_Revenue",

    "Implied_Units",
    "Ratio",

    "normal_records",
    "regional_median",
    "regional_min",
    "regional_max",

    "Recorded_Error",
    "Implied_Error",
    "Implied_Closer",

    "Review_Category",
    "Raw_Load_Timestamp"
]

missing_columns = [
    column for column in columns
    if column not in review.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

review = review[columns].sort_values(
    ["Review_Category", "SKU_ID", "Date"]
)


# ============================================================
# 10. SAVE REPORT
# ============================================================

output = REPORTS / "quantity_scaling_10x_review.csv"

review.to_csv(output, index=False)


# ============================================================
# 11. PRINT SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("10X QUANTITY SCALING REVIEW")
print("=" * 60)

print("\nTotal records:", len(review))

print("\nReview category counts:")
print(
    review["Review_Category"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nSKU normalization examples:")
for sku in ["PMP_066", "PMP-066", "THM-20",
            "THM-020", "ELA062", "ELA-062"]:
    print(f"{sku:12} -> {normalize_sku(sku)}")

print("\nCustomer breakdown:")
print(
    review.groupby("Raw_Customer_Name").size()
    .sort_values(ascending=False)
    .head(15)
    .to_string()
)

print("\nSales channel breakdown:")
print(
    review.groupby("Raw_Sales_Channel")
    .size()
    .to_string()
)

print("\nProduct family breakdown:")
print(
    review.groupby("Product_Family")
    .size()
    .to_string()
)

print("\nSaved:", output)
