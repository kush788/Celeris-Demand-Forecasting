
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW, REPORTS


# Normalize spelling, casing, punctuation and common abbreviations
REGION_MAPPING = {
    # India
    "INDIA": "India",

    # Asia Pacific
    "ASIA PACIFIC": "Asia Pacific",
    "ASIA-PACIFIC": "Asia Pacific",
    "APAC": "Asia Pacific",

    # Europe
    "EUROPE": "Europe",
    "EU": "Europe",

    # Latin America
    "LATIN AMERICA": "Latin America",
    "LATIN-AMERICA": "Latin America",
    "LATAM": "Latin America",

    # North America
    "NORTH AMERICA": "North America",
    "N. AMERICA": "North America",

    # Middle East & Africa
    "MIDDLE EAST & AFRICA": "Middle East & Africa",
    "MIDDLE EAST AND AFRICA": "Middle East & Africa",
    "ME&A": "Middle East & Africa",
    "MEA": "Middle East & Africa",
}


def normalize_region_key(value):
    if pd.isna(value):
        return None

    return " ".join(
        str(value).strip().upper().split()
    )


def main():
    input_path = DATA_PROCESSED / "train_cleaned.parquet"
    output_path = DATA_PROCESSED / "train_cleaned_region_normalized.parquet"

    sales = pd.read_parquet(input_path)
    test = pd.read_csv(DATA_RAW / "test.csv")

    # Preserve the original region values
    if "Region_Raw" not in sales.columns:
        sales["Region_Raw"] = sales["Region"].copy()

    # Normalize training regions
    sales["Region_Key"] = sales["Region"].apply(normalize_region_key)
    sales["Region"] = sales["Region_Key"].map(REGION_MAPPING)

    # Normalize test regions using the same mapping
    test["Region_Key"] = test["Region"].apply(normalize_region_key)
    test["Region_Normalized"] = test["Region_Key"].map(REGION_MAPPING)

    # Check for values that were not mapped
    unmapped_train = sales.loc[
        sales["Region"].isna(), "Region_Raw"
    ].drop_duplicates().tolist()

    unmapped_test = test.loc[
        test["Region_Normalized"].isna(), "Region"
    ].drop_duplicates().tolist()

    if unmapped_train or unmapped_test:
        raise ValueError(
            f"Unmapped training regions: {unmapped_train}\n"
            f"Unmapped test regions: {unmapped_test}"
        )

    # Replace the training region with its canonical value
    sales.drop(columns=["Region_Key"], inplace=True)

    # Create an audit report showing how aliases were mapped
    region_report = (
        sales.groupby(["Region_Raw", "Region"], dropna=False)
        .size()
        .reset_index(name="records")
        .sort_values(["Region", "records"], ascending=[True, False])
    )

    REPORTS.mkdir(parents=True, exist_ok=True)
    region_report.to_csv(
        REPORTS / "region_normalization_report.csv",
        index=False
    )

    # Save to a separate file; do not overwrite the original cleaned file
    sales.to_parquet(output_path, index=False)

    print("\n========== REGION NORMALIZATION ==========")
    print("Training rows:", len(sales))
    print("Original unique region labels:", sales["Region_Raw"].nunique())
    print("Canonical training regions:", sales["Region"].nunique())
    print("\nTraining region counts:")
    print(sales["Region"].value_counts().to_string())

    print("\nTest unique region labels:", test["Region"].nunique())
    print("\nTest region counts:")
    print(test["Region_Normalized"].value_counts().to_string())

    print("\nTraining and test canonical regions match:",
          set(sales["Region"].unique()) == set(test["Region_Normalized"].unique()))

    print("\nUnmapped training regions:", unmapped_train)
    print("Unmapped test regions:", unmapped_test)

    print("\nSaved normalized training data:")
    print(output_path)

    print("\nSaved mapping audit:")
    print(REPORTS / "region_normalization_report.csv")


if __name__ == "__main__":
    main()
