from pathlib import Path

path = Path("scripts/rolling_origin_strict_backtest.py")
source = path.read_text(encoding="utf-8")

anchor = "HYBRID_ZERO_THRESHOLD = 0.10\n"

definitions = '''

# Features excluded because historical availability is unverified.
macro_features = {
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
}

lifecycle_features = {
    "Lifecycle_Status",
    "has_eol_date",
    "months_to_eol",
}
'''

if "macro_features = {" in source:
    print("Feature definitions already exist. No changes made.")
elif anchor not in source:
    raise RuntimeError("Could not find insertion point.")
else:
    source = source.replace(anchor, anchor + definitions, 1)
    path.write_text(source, encoding="utf-8")
    print("Added missing feature definitions.")
