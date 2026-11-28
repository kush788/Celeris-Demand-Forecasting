import pandas as pd

input_path = "reports/final_validation_anomaly_audit.csv"
df = pd.read_csv(input_path)

df["Quantity_Ratio"] = (
    df["Recorded_Units"] / df["Implied_Units"]
)

df["Historical_Deviation"] = (
    df["Implied_Units"] - df["Historical_Median_Units"]
).abs() / df["Historical_Median_Units"].replace(0, pd.NA)

df["Price_Ratio"] = (
    df["Unit_Price"] / df["Historical_Median_Price"]
)

def classify(row):
    quantity_ratio = row["Quantity_Ratio"]
    historical_deviation = row["Historical_Deviation"]
    price_ratio = row["Price_Ratio"]

    if (
        80 <= quantity_ratio <= 120
        and historical_deviation <= 0.50
        and 0.70 <= price_ratio <= 1.30
    ):
        return "STRONG_SUSPECTED_100X_QUANTITY_SCALING"

    return "REQUIRES_INDIVIDUAL_REVIEW"

df["Evidence_Classification"] = df.apply(classify, axis=1)

df["Validation_Treatment"] = (
    "RETAIN_ORIGINAL_ACTUAL_FOR_PRIMARY_BACKTEST"
)

df["Correction_Status"] = "NOT_APPLIED"

df["Recommended_Action"] = (
    "FLAG_FOR_DATA_OWNER_CONFIRMATION; "
    "DO_NOT_AUTOMATICALLY_CORRECT_VALIDATION_ACTUAL"
)

output = "reports/final_validation_anomaly_classification.csv"
df.to_csv(output, index=False)

print("\n========== FINAL CLASSIFICATION ==========")
print(
    df[
        [
            "SKU_ID",
            "Region",
            "Recorded_Units",
            "Implied_Units",
            "Historical_Median_Units",
            "Quantity_Ratio",
            "Evidence_Classification",
            "Validation_Treatment",
            "Correction_Status",
        ]
    ].round(3).to_string(index=False)
)

print("\n========== CLASSIFICATION COUNTS ==========")
print(df["Evidence_Classification"].value_counts().to_string())

print("\nSaved:", output)
