import re
import pandas as pd
from pathlib import Path

REPORTS = Path("reports")
DATA = Path("data/processed/train_cleaned.parquet")

def norm_sku(x):
    s = re.sub(r"[^A-Z0-9]", "", str(x).upper())
    m = re.match(r"^(.*?)(\d+)$", s)
    return m.group(1) + str(int(m.group(2))) if m else s

def norm_region(x):
    s = re.sub(r"[^A-Z0-9]", "", str(x).upper())
    aliases = {
        "APAC": "ASIA PACIFIC", "ASIAPACIFIC": "ASIA PACIFIC",
        "EU": "EUROPE", "EUROPE": "EUROPE",
        "LATAM": "LATIN AMERICA", "LATINAMERICA": "LATIN AMERICA",
        "INDIA": "INDIA",
        "NA": "NORTH AMERICA", "NORTHAMERICA": "NORTH AMERICA",
        "MEA": "MIDDLE EAST AFRICA",
        "MIDDLEEASTAFRICA": "MIDDLE EAST AFRICA",
    }
    return aliases.get(s, s)

def first_col(df, names):
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series(index=df.index, dtype="object")

# ---------- Generate strict prior-only 0.1X report ----------
df = pd.read_parquet(DATA)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["SKU_KEY"] = df["SKU_ID"].map(norm_sku)
region_col = "Region" if "Region" in df.columns else "Region_Group"
df["REGION_KEY"] = df[region_col].map(norm_region)

units = pd.to_numeric(df["Units_Sold"], errors="coerce")
revenue = pd.to_numeric(df["Revenue_USD"], errors="coerce")
price = pd.to_numeric(df["Unit_Price_USD"], errors="coerce")
df["Implied_Units"] = revenue / price.where(price.ne(0))
df["Ratio"] = units / df["Implied_Units"].where(df["Implied_Units"].ne(0))

normal = df[df["Ratio"].between(0.99, 1.01)].copy()
anomalies = df[df["Ratio"].between(0.099, 0.101)].copy()

rows = []
for idx, r in anomalies.iterrows():
    prior = normal[
        (normal["SKU_KEY"] == r["SKU_KEY"]) &
        (normal["REGION_KEY"] == r["REGION_KEY"]) &
        (normal["Date"] < r["Date"])
    ]
    median = prior["Units_Sold"].median()
    recorded_error = abs(r["Units_Sold"] - median) if pd.notna(median) else None
    implied_error = abs(r["Implied_Units"] - median) if pd.notna(median) else None

    if len(prior) == 0:
        category = "NO_PRIOR_BASELINE"
    elif recorded_error < implied_error:
        category = "RECORDED_QUANTITY_CLOSER"
    elif implied_error < recorded_error:
        category = "IMPLIED_QUANTITY_CLOSER"
    else:
        category = "TIE"

    rows.append({
        "Record_ID": r.get("Record_ID"),
        "Date": r["Date"],
        "SKU_ID": r["SKU_ID"],
        "Region_Group": r[region_col],
        "Recorded_Units": r["Units_Sold"],
        "Implied_Units": r["Implied_Units"],
        "Prior_Records": len(prior),
        "Prior_Median": median,
        "Recorded_Error": recorded_error,
        "Implied_Error": implied_error,
        "Review_Category": category,
    })

zero_one = pd.DataFrame(rows)
zero_one.to_csv(REPORTS / "quantity_scaling_01x_prior_only_review.csv", index=False)

# ---------- Standardize and combine the three reports ----------
def standardize(path, ratio_group, category_col, unit_cols, implied_cols,
                prior_count_cols, median_cols, recorded_error_cols,
                implied_error_cols):
    d = pd.read_csv(path)
    out = pd.DataFrame(index=d.index)
    out["Ratio_Group"] = ratio_group
    out["Record_ID"] = first_col(d, ["Record_ID"])
    out["Date"] = first_col(d, ["Date"])
    out["SKU_ID"] = first_col(d, ["SKU_ID"])
    out["Region"] = first_col(d, ["Region_Group", "Region"])
    out["Recorded_Units"] = first_col(d, unit_cols)
    out["Implied_Units"] = first_col(d, implied_cols)
    out["Prior_Records"] = first_col(d, prior_count_cols)
    out["Prior_Median"] = first_col(d, median_cols)
    out["Recorded_Error"] = first_col(d, recorded_error_cols)
    out["Implied_Error"] = first_col(d, implied_error_cols)
    out["Review_Category"] = first_col(d, [category_col])
    out["Raw_Match_Status"] = first_col(d, ["Raw_Match_Status"])
    out["Units_Match"] = first_col(d, ["Units_Match"])
    return out

reports = [
    standardize(
        REPORTS / "quantity_scaling_01x_prior_only_review.csv", "0.1X",
        "Review_Category", ["Recorded_Units"], ["Implied_Units"],
        ["Prior_Records"], ["Prior_Median"], ["Recorded_Error"],
        ["Implied_Error"]
    ),
    standardize(
        REPORTS / "quantity_scaling_10x_prior_only_review.csv", "10X",
        "Prior_Review_Category", ["Raw_Units_Sold"], ["Implied_Units"],
        ["Prior_Records"], ["Prior_Median"],
        ["Prior_Recorded_Error", "Recorded_Error"],
        ["Prior_Implied_Error", "Implied_Error"]
    ),
    standardize(
        REPORTS / "quantity_scaling_100x_prior_only_review.csv", "100X",
        "Review_Category", ["Recorded_Units"], ["Implied_Units"],
        ["Prior_Records"], ["Prior_Median"],
        ["Recorded_Error"], ["Implied_Error"]
    ),
]

combined = pd.concat(reports, ignore_index=True)
combined["Proposed_Disposition"] = "MANUAL_REVIEW"

combined.loc[
    (combined["Ratio_Group"] == "0.1X") &
    (combined["Review_Category"] == "RECORDED_QUANTITY_CLOSER"),
    "Proposed_Disposition"
] = "RETAIN_RECORDED_QUANTITY"

combined.loc[
    (combined["Ratio_Group"] == "0.1X") &
    (combined["Review_Category"] == "NO_PRIOR_BASELINE"),
    "Proposed_Disposition"
] = "UNRESOLVED_NO_BASELINE"

combined.loc[
    (combined["Ratio_Group"] == "0.1X") &
    (combined["Review_Category"] == "IMPLIED_QUANTITY_CLOSER"),
    "Proposed_Disposition"
] = "INVESTIGATE_IMPLIED_QUANTITY"

combined.to_csv(REPORTS / "quantity_scaling_consolidated_audit.csv", index=False)

print("\n========== CONSOLIDATED AUDIT ==========")
print("Total rows:", len(combined))
print("\nBy ratio group:")
print(combined["Ratio_Group"].value_counts().sort_index().to_string())
print("\nBy ratio group and review category:")
print(combined.groupby(["Ratio_Group", "Review_Category"]).size().to_string())
print("\nProposed dispositions:")
print(combined["Proposed_Disposition"].value_counts().to_string())
print("\nDuplicate Record_IDs:", combined["Record_ID"].duplicated().sum())
print("\nSaved:")
print("reports/quantity_scaling_01x_prior_only_review.csv")
print("reports/quantity_scaling_consolidated_audit.csv")
