
import re
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def normalize_sku(value, valid_skus):
    if pd.isna(value):
        return None

    match = re.fullmatch(
        r"([A-Z]+)[\s_-]*(\d+)",
        str(value).strip().upper()
    )

    if not match:
        return None

    canonical = (
        f"{match.group(1)}-{match.group(2).zfill(3)}"
    )

    return canonical if canonical in valid_skus else None


def main():
    train = pd.read_csv(DATA_RAW / "train.csv")
    master = pd.read_csv(DATA_RAW / "sku_master.csv")

    valid_skus = set(
        master["SKU_ID"].astype(str).str.strip().str.upper()
    )

    train["Load_Timestamp"] = pd.to_datetime(
        train["Load_Timestamp"], errors="coerce"
    )

    train["SKU_ID_Canonical"] = train["SKU_ID"].apply(
        lambda x: normalize_sku(x, valid_skus)
    )

    train["Date_Parsed"] = pd.to_datetime(
        train["Date"], errors="coerce"
    ).dt.to_period("M").dt.to_timestamp()

    train["Region_Normalized"] = (
        train["Region"].astype("string").str.strip()
    )

    print("Raw rows:", len(train))

    # Keep the latest version of each Record_ID.
    # Exact ties are safe because the audit established
    # that tied records have identical business values.
    deduped = (
        train.sort_values("Load_Timestamp")
        .drop_duplicates("Record_ID", keep="last")
        .copy()
    )

    print("Rows after Record_ID deduplication:", len(deduped))
    print("Rows removed:", len(train) - len(deduped))

    keys = [
        "Date_Parsed",
        "SKU_ID_Canonical",
        "Region_Normalized"
    ]

    valid = deduped.dropna(subset=keys)

    duplicate_mask = valid.duplicated(
        subset=keys, keep=False
    )

    duplicate_rows = valid[duplicate_mask]

    duplicate_groups = (
        duplicate_rows.groupby(keys)
        .size()
        .reset_index(name="records")
    )

    print("\n========== POST-DEDUPLICATION KEYS ==========")
    print("Valid business-key rows:", len(valid))
    print("Duplicate business-key groups:", len(duplicate_groups))
    print("Rows in duplicate groups:", len(duplicate_rows))

    print("\nDuplicate group size distribution:")
    if len(duplicate_groups):
        print(duplicate_groups["records"].value_counts().sort_index())
    else:
        print("No duplicate business keys.")

    print("\nFirst 20 remaining duplicate groups:")
    print(duplicate_groups.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
