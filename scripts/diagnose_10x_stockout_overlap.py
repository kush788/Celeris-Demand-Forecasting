
from pathlib import Path
import pandas as pd

proposal_path = Path("reports/quantity_scaling_10x_correction_proposal.csv")
stockout_path = Path("data/processed/stockouts_normalized.parquet")

p = pd.read_csv(proposal_path)
s = pd.read_parquet(stockout_path)

# Normalize month
p["Month_Key"] = pd.to_datetime(p["Date"], errors="coerce").dt.to_period("M").astype(str)
s["Month_Key"] = pd.to_datetime(s["Date"], errors="coerce").dt.to_period("M").astype(str)

# Normalize SKU
p["SKU_Key"] = p["SKU_ID"].astype(str).str.strip().str.upper()
s["SKU_Key"] = s["SKU_ID"].astype(str).str.strip().str.upper()

# Normalize region
def normalize_region(value):
    value = str(value).strip().upper()
    mapping = {
        "APAC": "ASIA PACIFIC",
        "ASIA PACIFIC": "ASIA PACIFIC",
        "INDIA": "INDIA",
        "EUROPE": "EUROPE",
        "NORTH AMERICA": "NORTH AMERICA",
        "LATIN AMERICA": "LATIN AMERICA",
        "MIDDLE EAST & AFRICA": "MIDDLE EAST & AFRICA",
    }
    return mapping.get(value, value)

p["Region_Key"] = p["Region"].apply(normalize_region)
s["Region_Key"] = s["Region"].apply(normalize_region)

# Compare overlap by each dimension
def overlap(label, left, right):
    a = set(left.dropna().unique())
    b = set(right.dropna().unique())
    common = a & b
    print(f"{label}: {len(common)} common values")
    if common:
        print("  Examples:", sorted(common)[:10])

print("========== DATE RANGES ==========")
print("Proposal:", p["Month_Key"].min(), "to", p["Month_Key"].max())
print("Stockouts:", s["Month_Key"].min(), "to", s["Month_Key"].max())

print("\n========== DIMENSION OVERLAP ==========")
overlap("Month", p["Month_Key"], s["Month_Key"])
overlap("SKU", p["SKU_Key"], s["SKU_Key"])
overlap("Region", p["Region_Key"], s["Region_Key"])

print("\n========== COMBINED KEY OVERLAP ==========")
for columns, label in [
    (["Month_Key", "SKU_Key"], "Month + SKU"),
    (["Month_Key", "Region_Key"], "Month + Region"),
    (["SKU_Key", "Region_Key"], "SKU + Region"),
    (["Month_Key", "SKU_Key", "Region_Key"], "Month + SKU + Region"),
]:
    left = set(map(tuple, p[columns].drop_duplicates().to_numpy()))
    right = set(map(tuple, s[columns].drop_duplicates().to_numpy()))
    print(f"{label}: {len(left & right)} common keys")

print("\n========== PROPOSAL KEY EXAMPLES ==========")
print(p[["Month_Key", "SKU_Key", "Region_Key"]].head(15).to_string(index=False))

print("\n========== STOCKOUT KEY EXAMPLES ==========")
print(s[["Month_Key", "SKU_Key", "Region_Key"]].head(15).to_string(index=False))
