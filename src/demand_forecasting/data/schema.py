"""Expected input schemas from the assignment specification."""

REQUIRED_COLUMNS = {
    "train.csv": [
        "Record_ID", "Date", "Year", "Month", "Product_Family",
        "Business_Unit", "SKU_ID", "SKU_Description", "Customer_Name",
        "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD",
        "Revenue_USD", "Load_Timestamp",
    ],
    "test.csv": [
        "Date", "Year", "Month", "Product_Family", "Business_Unit",
        "SKU_ID", "SKU_Description", "Customer_Name", "Sales_Channel", "Region",
    ],
    "macro_indicators.csv": [
        "Date", "Year", "Month", "ISM_Manufacturing_PMI",
        "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
        "Raw_Material_Cost_Index", "New_Vehicle_Orders_Index",
        "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index",
    ],
    "sku_master.csv": [
        "SKU_ID", "Product_Family", "Business_Unit", "SKU_Description",
        "Size_Class", "Powertrain_Application", "Launch_Date", "EOL_Date",
        "Replaces_SKU", "Lifecycle_Status",
    ],
    "events_calendar.csv": [
        "Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value",
        "Event_Type", "Description",
    ],
    "inventory_stockouts.csv": [
        "Date", "SKU_ID", "Region", "Requested_Units", "Carried_In_Units",
        "Shipped_Units", "Backordered_Units", "Lost_Units", "Fill_Rate_Pct",
        "Stockout_Days", "Reason",
    ],
    "sample_submission.csv": [
        "Date", "SKU_ID", "Region", "Units_Sold_Forecast",
    ],
}
