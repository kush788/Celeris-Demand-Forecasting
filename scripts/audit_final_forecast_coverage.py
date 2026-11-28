import pandas as pd

train = pd.read_parquet("data/processed/train_modeling_base.parquet")
test = pd.read_parquet("data/processed/test_modeling_base.parquet")

train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

cutoff = pd.Timestamp("2026-10-01")

historical = train[train["Date"] <= cutoff].copy()

history_pairs = set(
    historical[["SKU_ID", "Region"]]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

test_pairs = test[["SKU_ID", "Region"]].drop_duplicates()

test_pairs["Has_Historical_Pair"] = [
    (sku, region) in history_pairs
    for sku, region in test_pairs.itertuples(index=False, name=None)
]

test_pairs["Pair_Type"] = test_pairs["Has_Historical_Pair"].map({
    True: "ESTABLISHED",
    False: "COLD_START",
})

print("\n========== FINAL TEST PAIR COVERAGE ==========")
print(test_pairs["Pair_Type"].value_counts().to_string())

print("\n========== COLD-START PAIRS ==========")
print(
    test_pairs[test_pairs["Pair_Type"] == "COLD_START"]
    .to_string(index=False)
)

print("\n========== COLD-START SKU COUNTS ==========")
print(
    test_pairs[test_pairs["Pair_Type"] == "COLD_START"]
    .groupby("SKU_ID")
    .size()
    .to_string()
)

print("\n========== PLANNED SKU COVERAGE ==========")
planned_skus = {"PMP-020", "PTC-029", "THM-012"}

cold_pairs = test_pairs[test_pairs["Pair_Type"] == "COLD_START"]

print("Cold-start pairs:", len(cold_pairs))
print(
    "Cold-start pairs belonging to planned SKUs:",
    cold_pairs["SKU_ID"].isin(planned_skus).sum()
)
print(
    "Cold-start pairs outside planned SKUs:",
    (~cold_pairs["SKU_ID"].isin(planned_skus)).sum()
)

print("\n========== TEST ROW COUNTS ==========")
print("Total test rows:", len(test))
print(
    "Established rows:",
    test.merge(
        test_pairs[test_pairs["Pair_Type"] == "ESTABLISHED"][["SKU_ID", "Region"]],
        on=["SKU_ID", "Region"],
    ).shape[0]
)
print(
    "Cold-start rows:",
    test.merge(
        cold_pairs[["SKU_ID", "Region"]],
        on=["SKU_ID", "Region"],
    ).shape[0]
)
