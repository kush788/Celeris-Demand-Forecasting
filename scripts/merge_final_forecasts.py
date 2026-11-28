import json
import pandas as pd
import numpy as np

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_FORECASTS,
    REPORTS,
)

# --------------------------------------------------
# INPUT FILES
# --------------------------------------------------

established_path = (
    DATA_FORECASTS /
    "established_xgb_recursive_forecasts_final_bss036.csv"
)

cold_start_path = (
    DATA_FORECASTS /
    "planned_cold_start_forecasts.csv"
)

test_path = DATA_PROCESSED / "test_modeling_base.parquet"

output_path = (
    DATA_FORECASTS /
    "celeris_final_demand_forecasts.csv"
)

report_path = (
    REPORTS /
    "celeris_final_forecast_merge_audit.json"
)

# --------------------------------------------------
# LOAD INPUTS
# --------------------------------------------------

established = pd.read_csv(established_path)
cold_start = pd.read_csv(cold_start_path)
test = pd.read_parquet(test_path)

for df in (established, cold_start, test):
    df["Date"] = pd.to_datetime(df["Date"]).dt.to_period("M").dt.to_timestamp()

print("========== INPUT COUNTS ==========")
print("Established rows:", len(established))
print("Cold-start rows:", len(cold_start))
print("Original test rows:", len(test))

# --------------------------------------------------
# STANDARDIZE ESTABLISHED FORECASTS
# --------------------------------------------------

established_final = established[
    [
        "Date",
        "SKU_ID",
        "Region",
        "Forecast_Raw",
        "Units_Sold_Forecast",
    ]
].copy()

established_final["Forecast_Method"] = "FINAL_XGBOOST_RECURSIVE"
established_final["Pair_Type"] = "ESTABLISHED"

for column in [
    "Launch_Date",
    "Months_Since_Launch",
    "Selected_Cohort",
    "Comparable_SKU_Count",
    "Prediction_Status",
]:
    established_final[column] = np.nan

# --------------------------------------------------
# STANDARDIZE COLD-START FORECASTS
# --------------------------------------------------

cold_start_final = cold_start[
    [
        "Date",
        "SKU_ID",
        "Region",
        "Raw_Forecast",
        "Units_Sold_Forecast",
        "Launch_Date",
        "Months_Since_Launch",
        "Selected_Cohort",
        "Comparable_SKU_Count",
        "Prediction_Status",
    ]
].copy()

cold_start_final = cold_start_final.rename(
    columns={"Raw_Forecast": "Forecast_Raw"}
)

cold_start_final["Forecast_Method"] = "LAUNCH_AGE_COHORT"
cold_start_final["Pair_Type"] = "COLD_START"

# --------------------------------------------------
# COMBINE
# --------------------------------------------------

final = pd.concat(
    [established_final, cold_start_final],
    ignore_index=True,
)

final = final[
    [
        "Date",
        "SKU_ID",
        "Region",
        "Forecast_Raw",
        "Units_Sold_Forecast",
        "Forecast_Method",
        "Pair_Type",
        "Launch_Date",
        "Months_Since_Launch",
        "Selected_Cohort",
        "Comparable_SKU_Count",
        "Prediction_Status",
    ]
].copy()

final = final.sort_values(
    ["Date", "SKU_ID", "Region"]
).reset_index(drop=True)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

keys = ["Date", "SKU_ID", "Region"]

duplicate_keys = int(final.duplicated(keys).sum())

missing_forecasts = int(
    final["Units_Sold_Forecast"].isna().sum()
)

negative_forecasts = int(
    (final["Units_Sold_Forecast"] < 0).sum()
)

non_finite_forecasts = int(
    (~np.isfinite(final["Units_Sold_Forecast"])).sum()
)

# Compare final forecast keys with original test keys.
final_keys = set(map(tuple, final[keys].itertuples(index=False, name=None)))
test_keys = set(map(tuple, test[keys].itertuples(index=False, name=None)))

missing_test_keys = len(test_keys - final_keys)
unexpected_keys = len(final_keys - test_keys)

pair_counts = final.groupby("Pair_Type").apply(lambda g: g[["SKU_ID", "Region"]].drop_duplicates().shape[0]).to_dict()
row_counts = final.groupby("Pair_Type").size().to_dict()

method_counts = final.groupby("Forecast_Method").size().to_dict()

cold_status_counts = (
    final.loc[final["Pair_Type"] == "COLD_START", "Prediction_Status"]
    .value_counts(dropna=False)
    .to_dict()
)

summary = {
    "total_forecast_rows": int(len(final)),
    "unique_sku_region_pairs": int(
        final[["SKU_ID", "Region"]].drop_duplicates().shape[0]
    ),
    "forecast_months": int(final["Date"].nunique()),
    "forecast_start": str(final["Date"].min().date()),
    "forecast_end": str(final["Date"].max().date()),
    "duplicate_monthly_keys": duplicate_keys,
    "missing_forecasts": missing_forecasts,
    "negative_forecasts": negative_forecasts,
    "non_finite_forecasts": non_finite_forecasts,
    "missing_test_keys": missing_test_keys,
    "unexpected_forecast_keys": unexpected_keys,
    "rows_by_pair_type": {k: int(v) for k, v in row_counts.items()},
    "pairs_by_pair_type": {k: int(v) for k, v in pair_counts.items()},
    "rows_by_forecast_method": {k: int(v) for k, v in method_counts.items()},
    "cold_start_prediction_status": {
        str(k): int(v) for k, v in cold_status_counts.items()
    },
    "forecast_min": float(final["Units_Sold_Forecast"].min()),
    "forecast_max": float(final["Units_Sold_Forecast"].max()),
    "forecast_mean": float(final["Units_Sold_Forecast"].mean()),
    "forecast_median": float(final["Units_Sold_Forecast"].median()),
    "output": str(output_path),
}

print("\n========== FINAL FORECAST MERGE AUDIT ==========")
print(json.dumps(summary, indent=4))

# --------------------------------------------------
# STRICT ASSERTIONS
# --------------------------------------------------

assert len(established) == 58102
assert len(cold_start) == 117
assert len(final) == 58219

assert final[["SKU_ID", "Region"]].drop_duplicates().shape[0] == 3068
assert final["Date"].nunique() == 19

assert row_counts.get("ESTABLISHED", 0) == 58102
assert row_counts.get("COLD_START", 0) == 117

assert pair_counts.get("ESTABLISHED", 0) == 3058
assert pair_counts.get("COLD_START", 0) == 10

assert duplicate_keys == 0
assert missing_forecasts == 0
assert negative_forecasts == 0
assert non_finite_forecasts == 0
assert missing_test_keys == 0
assert unexpected_keys == 0

assert (final.loc[
    final["Pair_Type"] == "COLD_START",
    "Prediction_Status"
] == "PREDICTED").all()

# --------------------------------------------------
# SAVE
# --------------------------------------------------

final.to_csv(output_path, index=False)

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nSUCCESS: Final forecasts passed all validation checks.")
print("Saved forecast:", output_path)
print("Saved audit:", report_path)

