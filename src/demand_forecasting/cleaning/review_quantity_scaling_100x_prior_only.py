import re
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS,
)

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

clean = pd.read_parquet(
    DATA_PROCESSED / "train_cleaned.parquet"
)

raw = pd.read_csv(
    DATA_RAW / "train.csv",
    parse_dates=["Load_Timestamp"]
)

print("Cleaned rows:", len(clean))
print("Raw rows:", len(raw))

# --------------------------------------------------
# 2. Normalize SKU and region
# --------------------------------------------------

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

# --------------------------------------------------
# 3. Calculate implied units and identify 100X
# --------------------------------------------------

clean["Implied_Units"] = (
    clean["Revenue_USD"]
    / clean["Unit_Price_USD"].replace(0, np.nan)
)

clean["Ratio"] = clean["Units_Sold"] / clean["Implied_Units"]

is_100x = np.isclose(
    clean["Ratio"],
    100,
    rtol=0.00001,
    atol=0.0001
)

is_10x = np.isclose(
    clean["Ratio"],
    10,
    rtol=0.00001,
    atol=0.0001
)

is_01x = np.isclose(
    clean["Ratio"],
    0.1,
    rtol=0.00001,
    atol=0.0001
)

anomalies = clean[is_100x].copy()

# Exclude all identified scaling anomalies from baseline.
normal = clean[
    clean["Units_Sold"].gt(0)
    & clean["Implied_Units"].gt(0)
    & ~is_100x
    & ~is_10x
    & ~is_01x
].copy()

# --------------------------------------------------
# 4. Prepare prior-history groups
# --------------------------------------------------

groups = {
    key: group.sort_values("Date")
    for key, group in normal.groupby(
        ["SKU_KEY", "Region_Group"]
    )
}

# --------------------------------------------------
# 5. Strict prior-only review
# --------------------------------------------------

results = []

for _, anomaly in anomalies.iterrows():

    key = (
        anomaly["SKU_KEY"],
        anomaly["Region_Group"]
    )

    history = groups.get(key)

    if history is None:
        prior = normal.iloc[0:0]
    else:
        prior = history[
            history["Date"] < anomaly["Date"]
        ]

    count = len(prior)

    if count > 0:
        median = prior["Units_Sold"].median()

        recorded_error = abs(
            anomaly["Units_Sold"] - median
        )

        implied_error = abs(
            anomaly["Implied_Units"] - median
        )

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
        "Date": anomaly["Date"],
        "SKU_ID": anomaly["SKU_ID"],
        "Region_Group": anomaly["Region_Group"],
        "Recorded_Units": anomaly["Units_Sold"],
        "Implied_Units": anomaly["Implied_Units"],
        "Prior_Records": count,
        "Prior_Median": median,
        "Recorded_Error": recorded_error,
        "Implied_Error": implied_error,
        "Review_Category": category,
    })

review = pd.DataFrame(results)

# --------------------------------------------------
# 6. Verify against raw source
# --------------------------------------------------

raw_reference = raw.sort_values(
    "Load_Timestamp"
).drop_duplicates(
    "Record_ID",
    keep="last"
)

raw_reference = raw_reference[
    [
        "Record_ID",
        "Units_Sold",
        "Revenue_USD",
        "Unit_Price_USD",
    ]
].rename(columns={
    "Units_Sold": "Raw_Units_Sold",
    "Revenue_USD": "Raw_Revenue_USD",
    "Unit_Price_USD": "Raw_Unit_Price_USD",
})

review = review.merge(
    raw_reference,
    on="Record_ID",
    how="left",
    indicator=True,
    validate="one_to_one"
)

review["Raw_Match_Status"] = review["_merge"].map({
    "both": "MATCHED",
    "left_only": "NOT_FOUND",
})

review = review.drop(columns=["_merge"])

review["Raw_Units_Sold"] = pd.to_numeric(
    review["Raw_Units_Sold"],
    errors="coerce"
)

review["Units_Match"] = np.isclose(
    review["Recorded_Units"].to_numpy(dtype=float),
    review["Raw_Units_Sold"].to_numpy(dtype=float),
    equal_nan=True
)

# --------------------------------------------------
# 7. Save report
# --------------------------------------------------

REPORTS.mkdir(parents=True, exist_ok=True)

output = REPORTS / "quantity_scaling_100x_prior_only_review.csv"

review.to_csv(output, index=False)

# --------------------------------------------------
# 8. Print audit results
# --------------------------------------------------

print("\n========== STRICT 100X PRIOR-ONLY REVIEW ==========")

print("Total anomalies:", len(review))

print("\nCategories:")
print(
    review["Review_Category"]
    .value_counts()
    .to_string()
)

print("\nRaw source match status:")
print(
    review["Raw_Match_Status"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nUnits match raw source:")
print(
    review["Units_Match"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nCases without sufficient prior history:")

print(
    review[
        review["Review_Category"].isin([
            "NO_PRIOR_BASELINE",
            "LIMITED_PRIOR_BASELINE"
        ])
    ].to_string(index=False)
)

print("\nRecorded quantity closer:")

print(
    review[
        review["Review_Category"] == "RECORDED_QUANTITY_CLOSER"
    ].to_string(index=False)
)

print("\nSaved report:", output)
