
import re
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW

def sku_key(value):
    """Create a comparison key without assuming a SKU exists."""
    if pd.isna(value):
        return None

    value = str(value).strip().upper()
    match = re.fullmatch(r"([A-Z]+)[\s_-]*(\d+)", value)

    if not match:
        return None

    prefix, number = match.groups()
    return f"{prefix}-{int(number):03d}"

def main():
    train = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned_region_normalized.parquet"
    )

    test = pd.read_csv(DATA_RAW / "test.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    master["SKU_Key"] = master["SKU_ID"].apply(sku_key)

    if master["SKU_Key"].duplicated().any():
        raise ValueError("Duplicate normalized SKU keys in SKU master.")

    master_lookup = dict(
        zip(master["SKU_Key"], master["SKU_ID"])
    )

    train["SKU_Key"] = train["SKU_ID"].apply(sku_key)
    test["SKU_Key"] = test["SKU_ID"].apply(sku_key)

    train["SKU_Canonical"] = train["SKU_Key"].map(master_lookup)
    test["SKU_Canonical"] = test["SKU_Key"].map(master_lookup)

    print("\n========== SKU IDENTIFIER AUDIT ==========")
    print("Training rows:", len(train))
    print("Raw unique training SKUs:", train["SKU_ID"].nunique())
    print("Canonical training SKUs:", train["SKU_Canonical"].nunique())
    print("Master SKUs:", master["SKU_ID"].nunique())

    print("\nTraining unmapped rows:",
          train["SKU_Canonical"].isna().sum())

    print("Test rows:", len(test))
    print("Raw unique test SKUs:", test["SKU_ID"].nunique())
    print("Canonical test SKUs:", test["SKU_Canonical"].nunique())
    print("Test unmapped rows:", test["SKU_Canonical"].isna().sum())

    print("\n========== RAW SKU VARIANTS ==========")

    variants = (
        train.groupby("SKU_Canonical")["SKU_ID"]
        .agg(["nunique", "size"])
        .sort_values(["nunique", "size"], ascending=False)
    )

    print(variants.head(20).to_string())

    print("\n========== TEST SKU VALIDATION ==========")

    train_skus = set(train["SKU_Canonical"].dropna())
    test_skus = set(test["SKU_Canonical"].dropna())
    master_skus = set(master["SKU_ID"])

    print("Test SKUs missing from master:",
          sorted(test_skus - master_skus))

    print("Training SKUs missing from master:",
          sorted(train_skus - master_skus))

    print("Master SKUs absent from training:",
          sorted(master_skus - train_skus))

if __name__ == "__main__":
    main()