import json
import pandas as pd
import numpy as np

from pathlib import Path

forecast_path = Path("data/forecasts/celeris_final_demand_forecasts.csv")
report_dir = Path("reports")
report_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(forecast_path, parse_dates=["Date"])

target = "Units_Sold_Forecast"

# --------------------------------------------------
# 1. OVERALL QUALITY
# --------------------------------------------------

overall = {
    "rows": int(len(df)),
    "unique_skus": int(df["SKU_ID"].nunique()),
    "unique_regions": int(df["Region"].nunique()),
    "unique_sku_region_pairs": int(
        df[["SKU_ID", "Region"]].drop_duplicates().shape[0]
    ),
    "negative_raw_predictions": int((df["Forecast_Raw"] < 0).sum()),
    "zero_final_forecasts": int((df[target] == 0).sum()),
    "zero_final_forecast_pct": float((df[target] == 0).mean() * 100),
    "raw_negative_clipped_to_zero": int(
        ((df["Forecast_Raw"] < 0) & (df[target] == 0)).sum()
    ),
    "forecast_total": float(df[target].sum()),
    "forecast_mean": float(df[target].mean()),
    "forecast_median": float(df[target].median()),
    "forecast_std": float(df[target].std()),
    "forecast_min": float(df[target].min()),
    "forecast_max": float(df[target].max()),
}

# --------------------------------------------------
# 2. BY FORECAST METHOD
# --------------------------------------------------

by_method = (
    df.groupby("Forecast_Method")
    .agg(
        Rows=(target, "size"),
        Total_Forecast=(target, "sum"),
        Mean_Forecast=(target, "mean"),
        Median_Forecast=(target, "median"),
        Max_Forecast=(target, "max"),
        Zero_Forecasts=(target, lambda x: int((x == 0).sum())),
    )
    .reset_index()
)

# --------------------------------------------------
# 3. BY REGION
# --------------------------------------------------

by_region = (
    df.groupby("Region")
    .agg(
        Rows=(target, "size"),
        Total_Forecast=(target, "sum"),
        Mean_Forecast=(target, "mean"),
        Median_Forecast=(target, "median"),
        Max_Forecast=(target, "max"),
        Zero_Forecasts=(target, lambda x: int((x == 0).sum())),
    )
    .reset_index()
)

by_region["Zero_Forecast_Pct"] = (
    by_region["Zero_Forecasts"] / by_region["Rows"] * 100
)

# --------------------------------------------------
# 4. BY MONTH
# --------------------------------------------------

by_month = (
    df.groupby("Date")
    .agg(
        Rows=(target, "size"),
        Total_Forecast=(target, "sum"),
        Mean_Forecast=(target, "mean"),
        Median_Forecast=(target, "median"),
        Max_Forecast=(target, "max"),
        Zero_Forecasts=(target, lambda x: int((x == 0).sum())),
    )
    .reset_index()
)

# --------------------------------------------------
# 5. BY SKU
# --------------------------------------------------

by_sku = (
    df.groupby("SKU_ID")
    .agg(
        Rows=(target, "size"),
        Total_Forecast=(target, "sum"),
        Mean_Forecast=(target, "mean"),
        Max_Forecast=(target, "max"),
    )
    .reset_index()
    .sort_values("Total_Forecast", ascending=False)
)

# --------------------------------------------------
# 6. BY SKU-REGION PAIR
# --------------------------------------------------

by_pair = (
    df.groupby(["SKU_ID", "Region"])
    .agg(
        Rows=(target, "size"),
        Mean_Forecast=(target, "mean"),
        Median_Forecast=(target, "median"),
        Max_Forecast=(target, "max"),
        Total_Forecast=(target, "sum"),
        Zero_Forecasts=(target, lambda x: int((x == 0).sum())),
        Forecast_Method=("Forecast_Method", "first"),
    )
    .reset_index()
    .sort_values("Max_Forecast", ascending=False)
)

# --------------------------------------------------
# 7. HIGHEST INDIVIDUAL FORECASTS
# --------------------------------------------------

top_rows = df.nlargest(25, target)[
    [
        "Date",
        "SKU_ID",
        "Region",
        "Forecast_Raw",
        target,
        "Forecast_Method",
        "Pair_Type",
    ]
]

# --------------------------------------------------
# 8. SAVE AUDIT OUTPUTS
# --------------------------------------------------

by_method.to_csv(report_dir / "forecast_quality_by_method.csv", index=False)
by_region.to_csv(report_dir / "forecast_quality_by_region.csv", index=False)
by_month.to_csv(report_dir / "forecast_quality_by_month.csv", index=False)
by_sku.to_csv(report_dir / "forecast_quality_by_sku.csv", index=False)
by_pair.to_csv(report_dir / "forecast_quality_by_pair.csv", index=False)
top_rows.to_csv(report_dir / "forecast_quality_top_25_rows.csv", index=False)

with open(
    report_dir / "forecast_quality_overall.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(overall, f, indent=4)

# --------------------------------------------------
# 9. DISPLAY SUMMARY
# --------------------------------------------------

print("\n========== OVERALL FORECAST QUALITY ==========")
print(json.dumps(overall, indent=4))

print("\n========== BY FORECAST METHOD ==========")
print(by_method.to_string(index=False))

print("\n========== BY REGION ==========")
print(by_region.round(3).to_string(index=False))

print("\n========== BY MONTH ==========")
print(by_month.round(3).to_string(index=False))

print("\n========== TOP 15 SKUS BY TOTAL FORECAST ==========")
print(by_sku.head(15).round(3).to_string(index=False))

print("\n========== TOP 20 SKU-REGION PAIRS BY MAX FORECAST ==========")
print(by_pair.head(20).round(3).to_string(index=False))

print("\n========== TOP 25 INDIVIDUAL FORECAST ROWS ==========")
print(top_rows.round(3).to_string(index=False))

print("\nSaved audit reports in:", report_dir.resolve())
print("\nSUCCESS: Forecast distribution audit completed.")
