import pandas as pd

path = "reports/rolling_origin_final_policy_predictions.csv"

df = pd.read_csv(path)

print("\n========== SAVED PREDICTION SCHEMA ==========")
print(df.columns.tolist())

print("\n========== ROW COUNTS BY ORIGIN ==========")
print(df.groupby("Origin").size())

print("\n========== ROUTING STATISTICS ==========")
print(
    df.groupby("Origin")[
        ["Zero_Rate", "Historical_Median", "Forecast", "Units_Sold"]
    ].agg(["count", "min", "median", "max"]).to_string()
)

print("\n========== PAIR TYPE COUNTS ==========")
print(pd.crosstab(df["Origin"], df["Pair_Type"]))

print("\n========== CURRENT ROUTING ==========")
print(
    df.groupby(["Origin", "Routed_To_Median"]).size().to_string()
)
