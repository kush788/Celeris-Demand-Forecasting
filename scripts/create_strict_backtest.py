from pathlib import Path

path = Path("scripts/rolling_origin_strict_backtest.py")
source = path.read_text(encoding="utf-8")

# Remove all unverified macro indicators.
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

# Remove retrospective lifecycle fields.
lifecycle_features = {
    "Lifecycle_Status",
    "has_eol_date",
    "months_to_eol",
}

old_block = '''    df["Date"] = pd.to_datetime(df["Date"])

    all_results = []
'''

new_block = '''    df["Date"] = pd.to_datetime(df["Date"])

    # ------------------------------------------------
    # STRICT FEATURE POLICY
    # ------------------------------------------------

    # Event announcement dates are unavailable.
    event_features = {
        column for column in df.columns
        if column.startswith("event_")
    }

    excluded_features = (
        macro_features |
        lifecycle_features |
        event_features
    )

    excluded_features = sorted(
        column for column in excluded_features
        if column in df.columns
    )

    print("\\\\n========== STRICT FEATURE POLICY ==========")
    print("Features removed:", len(excluded_features))

    for column in excluded_features:
        print(" -", column)

    df = df.drop(columns=excluded_features)

    print("\\\\nRemaining source columns:", len(df.columns))

    all_results = []
'''

if old_block not in source:
    raise RuntimeError(
        "Could not locate the expected main() insertion point. "
        "Original script was not modified."
    )

source = source.replace(old_block, new_block, 1)

# Give this experiment its own output files.
source = source.replace(
    "rolling_origin_hybrid_",
    "rolling_origin_strict_"
)

source = source.replace(
    "MULTI-ORIGIN HYBRID BACKTEST",
    "MULTI-ORIGIN STRICT-FEATURE HYBRID BACKTEST"
)

# Record the feature policy in the JSON report.
old_report = '''        "hybrid_zero_threshold": HYBRID_ZERO_THRESHOLD,
        "total_prediction_rows": int(len(results)),
'''

new_report = '''        "hybrid_zero_threshold": HYBRID_ZERO_THRESHOLD,
        "feature_policy": "STRICT_NO_UNVERIFIED_MACRO_EVENTS_OR_RETROSPECTIVE_EOL",
        "excluded_features": excluded_features,
        "total_prediction_rows": int(len(results)),
'''

if old_report not in source:
    raise RuntimeError(
        "Could not locate the expected report insertion point."
    )

source = source.replace(old_report, new_report, 1)

path.write_text(source, encoding="utf-8")

print("Created:", path)
print("Original hybrid script remains unchanged.")
