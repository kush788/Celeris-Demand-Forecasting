import numpy as np
import pandas as pd

df = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)

keys = ["SKU_ID", "Region"]

df["Date"] = pd.to_datetime(df["Date"])

df["Expected_Median_Route"] = (
    (df["Pair_Type"] == "ESTABLISHED") &
    (df["Zero_Rate"] <= 0.10)
)

df["Actual_Median_Route"] = (
    df["Routed_To_Median"].astype(str).str.lower()
    .isin(["true", "1"])
)

df["Routing_Method"] = np.where(
    df["Expected_Median_Route"],
    "HISTORICAL_MEDIAN",
    "RECURSIVE_XGBOOST"
)

print("\n========== ROUTING FLAG VALIDATION ==========")

print(
    "Mismatches:",
    (
        df["Expected_Median_Route"] !=
        df["Actual_Median_Route"]
    ).sum()
)

print("\n========== DISTINCT SKU-REGION PAIRS BY ORIGIN ==========")

for origin, group in df.groupby("Origin"):

    print(f"\nOrigin: {origin}")

    for route, subset in group.groupby("Routing_Method"):

        pairs = subset[keys].drop_duplicates().shape[0]

        print(
            f"{route}: "
            f"{len(subset)} rows | "
            f"{pairs} distinct SKU-region pairs"
        )

print("\n========== ESTABLISHED PAIR ROUTING CONSISTENCY ==========")

est = df[df["Pair_Type"] == "ESTABLISHED"].copy()

pair_routes = (
    est.groupby(keys + ["Origin"])["Routing_Method"]
    .first()
    .unstack("Origin")
)

route_columns = list(pair_routes.columns)

pair_routes["Unique_Routes"] = (
    pair_routes[route_columns].nunique(axis=1)
)

print("Distinct established SKU-region pairs:", len(pair_routes))

print(
    "Same route in every origin:",
    (pair_routes["Unique_Routes"] == 1).sum()
)

print(
    "Different routes across origins:",
    (pair_routes["Unique_Routes"] > 1).sum()
)

print("\nRoute transition patterns:")

print(
    pair_routes.groupby(route_columns, dropna=False)
    .size()
    .sort_values(ascending=False)
    .to_string()
)

print("\n========== PAIRS THAT CHANGE ROUTE ==========")

changed = pair_routes[
    pair_routes["Unique_Routes"] > 1
]

print("Changed pairs:", len(changed))

if len(changed):
    print(changed.head(30).to_string())

print("\n========== COLD-START PAIR COUNTS ==========")

cold = df[df["Pair_Type"] == "COLD_START"]

print("Cold-start rows:", len(cold))

print(
    "Distinct cold-start SKU-region-origin combinations:",
    cold.groupby(keys + ["Origin"]).ngroups
)
