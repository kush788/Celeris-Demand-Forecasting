import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED

df = pd.read_parquet(
    DATA_PROCESSED / "train_demand_features.parquet"
)

print("\n========== REMAINING FEATURE AUDIT ==========")

excluded = {
    "Date",
    "Year",
    "Month",
    "Units_Sold",
    "SKU_Description",
    "Launch_Date",
    "EOL_Date",
    "Lifecycle_Status",
    "has_eol_date",
    "months_to_eol",
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
}

excluded.update(
    column for column in df.columns
    if column.startswith("event_")
)

remaining = [
    column for column in df.columns
    if column not in excluded
]

print("\nRemaining columns:")
for column in remaining:
    print("-", column)

print("\n========== STATIC ATTRIBUTE STABILITY ==========")

attributes = [
    "Product_Family",
    "Business_Unit",
    "Customer_Name",
    "Sales_Channel",
    "Size_Class",
    "Powertrain_Application",
    "Replaces_SKU",
    "Launch_Date",
]

for column in attributes:
    if column not in df.columns:
        continue

    counts = df.groupby("SKU_ID")[column].nunique(dropna=False)

    print(f"\n{column}")
    print("SKUs:", len(counts))
    print("SKUs with multiple values:", int((counts > 1).sum()))
    print("Maximum distinct values per SKU:", int(counts.max()))

print("\n========== LAUNCH DATE CHECK ==========")

if "Launch_Date" in df.columns:
    print("Missing launch dates:", int(df["Launch_Date"].isna().sum()))
    print("Distinct launch dates:", df["Launch_Date"].nunique())

