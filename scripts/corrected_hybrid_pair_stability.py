import pandas as pd

df = pd.read_csv(
    "reports/rolling_origin_final_policy_predictions.csv"
)

keys = ["SKU_ID", "Region"]
origins = ["2023-10", "2024-10", "2025-10"]

df["Routing_Method"] = (
    df["Routed_To_Median"].astype(str).str.lower()
    .map({"true": "HISTORICAL_MEDIAN", "1": "HISTORICAL_MEDIAN",
          "false": "RECURSIVE_XGBOOST", "0": "RECURSIVE_XGBOOST"})
)

est = df[df["Pair_Type"] == "ESTABLISHED"].copy()

print("\n========== MISSING KEY AUDIT ==========")
print("Rows with missing SKU:", est["SKU_ID"].isna().sum())
print("Rows with missing Region:", est["Region"].isna().sum())

print("\n========== DISTINCT PAIRS PER ORIGIN ==========")

for origin in origins:
    subset = est[est["Origin"] == origin]

    print(
        origin,
        "| rows:", len(subset),
        "| distinct pairs:",
        subset[keys].drop_duplicates().shape[0]
    )

pair_routes = (
    est.groupby(keys + ["Origin"], dropna=False)["Routing_Method"]
    .first()
    .unstack("Origin")
    .reindex(columns=origins)
)

present = pair_routes.notna().sum(axis=1)
unique_routes = pair_routes.nunique(axis=1)

pair_routes["Origins_Present"] = present
pair_routes["Unique_Routes"] = unique_routes

all_three = pair_routes[pair_routes["Origins_Present"] == 3]
two_or_more = pair_routes[pair_routes["Origins_Present"] >= 2]

stable_all_three = all_three[
    all_three["Unique_Routes"] == 1
]

changed_all_three = all_three[
    all_three["Unique_Routes"] > 1
]

changed_two_or_more = two_or_more[
    two_or_more["Unique_Routes"] > 1
]

print("\n========== CORRECTED STABILITY SUMMARY ==========")
print("Total distinct established pairs:", len(pair_routes))
print("Present in all 3 origins:", len(all_three))
print("Present in 2 or more origins:", len(two_or_more))
print("Present in only 1 origin:", (present == 1).sum())
print("Stable route across all 3 origins:", len(stable_all_three))
print("Changed route among pairs present in all 3:", len(changed_all_three))
print("Changed route among pairs present in 2+:", len(changed_two_or_more))

print("\n========== ROUTE PATTERNS ==========")
print(
    pair_routes.groupby(
        origins + ["Origins_Present", "Unique_Routes"],
        dropna=False
    ).size().sort_values(ascending=False).to_string()
)

print("\n========== CHANGED ROUTES ==========")
if len(changed_two_or_more):
    print(
        changed_two_or_more[
            origins + ["Origins_Present", "Unique_Routes"]
        ].to_string()
    )
else:
    print("No changed routes.")

print("\n========== COLD-START PAIR COUNTS ==========")
cold = df[df["Pair_Type"] == "COLD_START"]

for origin in origins:
    subset = cold[cold["Origin"] == origin]
    print(
        origin,
        "| rows:", len(subset),
        "| distinct pairs:",
        subset[keys].drop_duplicates().shape[0]
    )
