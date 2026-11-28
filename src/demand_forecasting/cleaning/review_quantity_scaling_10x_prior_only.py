import re
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

clean = pd.read_parquet(
    DATA_PROCESSED / "train_cleaned.parquet"
)

source = pd.read_csv(
    REPORTS / "quantity_scaling_10x_review.csv",
    parse_dates=["Date"]
)

def normalize_sku(value):
    compact = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    match = re.fullmatch(r"([A-Z]+)0*(\d+)", compact)
    if match:
        return f"{match.group(1)}{int(match.group(2))}"
    return compact

region_map = {
    "apac": "Asia Pacific",
    "asia pacific": "Asia Pacific",
    "eu": "Europe",
    "europe": "Europe",
    "india": "India",
    "latam": "Latin America",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "n. america": "North America",
    "north america": "North America",
    "me&a": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "middle east & africa": "Middle East & Africa",
}

clean["SKU_KEY"] = clean["SKU_ID"].map(normalize_sku)

region_text = clean["Region"].astype(str).str.strip()
clean["Region_Group"] = (
    region_text.str.lower().map(region_map).fillna(region_text)
)

clean["Implied_Units"] = (
    clean["Revenue_USD"]
    / clean["Unit_Price_USD"].replace(0, np.nan)
)

clean["Ratio"] = clean["Units_Sold"] / clean["Implied_Units"]

is_10x = np.isclose(clean["Ratio"], 10, rtol=0.00001, atol=0.0001)
is_100x = np.isclose(clean["Ratio"], 100, rtol=0.00001, atol=0.0001)
is_01x = np.isclose(clean["Ratio"], 0.1, rtol=0.00001, atol=0.0001)

normal = clean[
    clean["Units_Sold"].gt(0)
    & clean["Implied_Units"].gt(0)
    & ~is_10x
    & ~is_100x
    & ~is_01x
].copy()

groups = {
    key: group.sort_values("Date")
    for key, group in normal.groupby(["SKU_KEY", "Region_Group"])
}

results = []

for _, anomaly in source.iterrows():
    key = (
        normalize_sku(anomaly["SKU_ID"]),
        anomaly["Region_Group"]
    )

    history = groups.get(key)

    if history is None:
        prior = normal.iloc[0:0]
    else:
        prior = history[history["Date"] < anomaly["Date"]]

    count = len(prior)

    if count:
        median = prior["Units_Sold"].median()
        recorded_error = abs(anomaly["Raw_Units_Sold"] - median)
        implied_error = abs(anomaly["Implied_Units"] - median)
        implied_closer = implied_error < recorded_error
    else:
        median = np.nan
        recorded_error = np.nan
        implied_error = np.nan
        implied_closer = False

    if count == 0:
        category = "NO_PRIOR_BASELINE"
    elif count < 12:
        category = "LIMITED_PRIOR_BASELINE"
    elif implied_closer:
        category = "IMPLIED_QUANTITY_CLOSER"
    else:
        category = "RECORDED_QUANTITY_CLOSER"

    results.append({
        "Record_ID": anomaly["Record_ID"],
        "Prior_Records": count,
        "Prior_Median": median,
        "Prior_Recorded_Error": recorded_error,
        "Prior_Implied_Error": implied_error,
        "Prior_Implied_Closer": implied_closer,
        "Prior_Review_Category": category,
    })

result = pd.DataFrame(results)

report = source.merge(
    result,
    on="Record_ID",
    how="left",
    validate="one_to_one"
)

if len(report) != len(source):
    raise ValueError("Report row count changed unexpectedly.")

if report["Prior_Review_Category"].isna().any():
    raise ValueError("Some records did not receive a prior-only category.")

output = REPORTS / "quantity_scaling_10x_prior_only_review.csv"
report.to_csv(output, index=False)

print("\n========== PRIOR-ONLY AUDIT REPORT ==========")
print("Total records:", len(report))
print("\nCategories:")
print(report["Prior_Review_Category"].value_counts().to_string())

print("\nSaved:", output)
