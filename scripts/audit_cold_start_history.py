import pandas as pd

TRAIN_PATH = "data/processed/train_modeling_base.parquet"
BACKTEST_PATH = "reports/global_xgb_recursive_backtest_bss036_experimental.csv"

train = pd.read_parquet(TRAIN_PATH)
backtest = pd.read_csv(BACKTEST_PATH)

train["Date"] = pd.to_datetime(train["Date"])
cutoff = pd.Timestamp("2025-10-01")

history = train[train["Date"] <= cutoff].copy()
cold = backtest[backtest["Pair_Type"] == "COLD_START"]
pairs = cold[["SKU_ID", "Region"]].drop_duplicates()

# Metadata comes from the complete modeling base.
sku_metadata = (
    train[["SKU_ID", "Product_Family"]]
    .dropna(subset=["Product_Family"])
    .drop_duplicates()
)

metadata_conflicts = (
    sku_metadata.groupby("SKU_ID")["Product_Family"].nunique()
)
metadata_conflicts = metadata_conflicts[metadata_conflicts > 1]

if len(metadata_conflicts):
    raise ValueError(
        f"Conflicting product families: {metadata_conflicts.index.tolist()}"
    )

sku_metadata = sku_metadata.drop_duplicates("SKU_ID").set_index("SKU_ID")

results = []

for _, pair in pairs.iterrows():
    sku = pair["SKU_ID"]
    region = pair["Region"]

    family = (
        sku_metadata.loc[sku, "Product_Family"]
        if sku in sku_metadata.index else None
    )

    sku_full = train[train["SKU_ID"] == sku]
    sku_history = history[history["SKU_ID"] == sku]

    same_pair = sku_history[sku_history["Region"] == region]
    other_regions = sku_history[sku_history["Region"] != region]

    peers = history[
        (history["Product_Family"] == family)
        & (history["Region"] == region)
        & (history["SKU_ID"] != sku)
    ]

    peer_means = peers.groupby("SKU_ID")["Units_Sold"].mean()

    results.append({
        "SKU_ID": sku,
        "Region": region,
        "Product_Family": family,
        "Full_Train_Rows": len(sku_full),
        "First_Observed_Date": (
            sku_full["Date"].min() if len(sku_full) else None
        ),
        "Full_Train_Regions": ", ".join(
            sorted(sku_full["Region"].dropna().unique())
        ),
        "Pre_Cutoff_SKU_Rows": len(sku_history),
        "Same_Pair_History_Rows": len(same_pair),
        "SKU_Other_Region_Rows": len(other_regions),
        "SKU_Other_Region_Mean": other_regions["Units_Sold"].mean(),
        "SKU_Other_Region_Median": other_regions["Units_Sold"].median(),
        "Family_Region_Peer_SKUs": len(peer_means),
        "Family_Region_Peer_Mean": peer_means.mean(),
        "Family_Region_Peer_Median": peer_means.median(),
    })

audit = pd.DataFrame(results).sort_values(["SKU_ID", "Region"])

print("\n========== CORRECTED COLD-START HISTORICAL AUDIT ==========")
print(audit.round(2).to_string(index=False))

audit.to_csv(
    "reports/cold_start_historical_demand_audit.csv",
    index=False,
)

print("\nSaved: reports/cold_start_historical_demand_audit.csv")
