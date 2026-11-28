import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW

sku = pd.read_csv(DATA_RAW / "sku_master.csv")
events = pd.read_csv(DATA_RAW / "events_calendar.csv")

print("\n========== SKU LIFECYCLE AUDIT ==========")

print("\nLifecycle status counts:")
print(sku["Lifecycle_Status"].value_counts(dropna=False).to_string())

print("\nEOL date coverage:")
print("Total SKUs:", len(sku))
print("With EOL date:", sku["EOL_Date"].notna().sum())
print("Without EOL date:", sku["EOL_Date"].isna().sum())

sku["EOL_Date_Parsed"] = pd.to_datetime(
    sku["EOL_Date"], errors="coerce"
)

print("\nEOL years:")
print(
    sku["EOL_Date_Parsed"].dt.year
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print("\nSKUs with EOL dates:")
print(
    sku.loc[
        sku["EOL_Date"].notna(),
        ["SKU_ID", "Launch_Date", "EOL_Date", "Lifecycle_Status"]
    ].to_string(index=False)
)

print("\n========== EVENT TIMING AUDIT ==========")

events["Start_Parsed"] = pd.to_datetime(
    events["Start_Date"], errors="coerce"
)
events["End_Parsed"] = pd.to_datetime(
    events["End_Date"], errors="coerce"
)

print("\nEvent count by type:")
print(events["Event_Type"].value_counts(dropna=False).to_string())

print("\nEvent count by scope:")
print(events["Scope_Type"].value_counts(dropna=False).to_string())

print("\nEvents beginning during the backtest periods:")
mask = events["Start_Parsed"].between(
    "2023-11-01", "2026-10-31"
)
print(
    events.loc[
        mask,
        [
            "Event_ID", "Start_Date", "End_Date",
            "Scope_Type", "Scope_Value",
            "Event_Type", "Description"
        ]
    ].to_string(index=False)
)

print("\n========== MACRO DATA AUDIT ==========")

macro = pd.read_csv(DATA_RAW / "macro_indicators.csv")

print("\nMacro date range:")
print(macro["Date"].min(), "to", macro["Date"].max())

print("\nMissing values by macro feature:")
print(macro.isna().sum().to_string())

print("\nDuplicate months:")
print(macro["Date"].duplicated().sum())

