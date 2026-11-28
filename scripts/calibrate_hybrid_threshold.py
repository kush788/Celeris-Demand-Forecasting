import numpy as np
import pandas as pd

PATH = "reports/rolling_origin_final_policy_predictions.csv"

df = pd.read_csv(PATH)
df["Date"] = pd.to_datetime(df["Date"])

# Evaluate established pairs only.
df = df[df["Pair_Type"] == "ESTABLISHED"].copy()

selection = df[df["Origin"].isin(["2023-10", "2024-10"])].copy()
holdout = df[df["Origin"] == "2025-10"].copy()

thresholds = [
    0.00, 0.02, 0.05, 0.075, 0.10,
    0.125, 0.15, 0.20, 0.25, 0.30,
    0.40, 0.50, 0.75, 1.00
]

def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    denominator = np.abs(actual).sum()

    return {
        "Rows": len(actual),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.abs(error).sum() / denominator * 100
            if denominator else np.nan
        ),
        "Bias": error.sum(),
    }

def evaluate(data, threshold):
    routed = data["Zero_Rate"] <= threshold

    prediction = np.where(
        routed,
        data["Historical_Median"],
        data["Forecast"],
    )

    return metrics(data["Units_Sold"], prediction)

# Calibrate using only the first two origins.
calibration_rows = []

for threshold in thresholds:
    result = evaluate(selection, threshold)

    calibration_rows.append({
        "Threshold": threshold,
        **result,
    })

calibration = pd.DataFrame(calibration_rows)

best = calibration.sort_values(
    ["MAE", "RMSE"]
).iloc[0]

best_threshold = float(best["Threshold"])

print("\n========== THRESHOLD CALIBRATION ==========")
print(calibration.round(4).to_string(index=False))

print("\nSelected threshold:", best_threshold)
print("Selection origins: 2023-10 and 2024-10")

# Compare selected threshold against existing 10% policy.
print("\n========== CALIBRATION ORIGIN COMPARISON ==========")

for threshold in [0.00, 0.10, best_threshold, 1.00]:
    result = evaluate(selection, threshold)

    print(
        f"Threshold={threshold:.3f} | "
        f"MAE={result['MAE']:.4f} | "
        f"RMSE={result['RMSE']:.4f} | "
        f"WAPE={result['WAPE_pct']:.4f}% | "
        f"Bias={result['Bias']:.2f}"
    )

# Apply the locked threshold to the untouched 2025 origin.
print("\n========== UNTOUCHED 2025 HOLDOUT ==========")

for threshold in [0.10, best_threshold]:
    result = evaluate(holdout, threshold)

    print(
        f"Threshold={threshold:.3f} | "
        f"MAE={result['MAE']:.4f} | "
        f"RMSE={result['RMSE']:.4f} | "
        f"WAPE={result['WAPE_pct']:.4f}% | "
        f"Bias={result['Bias']:.2f}"
    )

# Compare against recursive and historical-median baselines.
print("\n========== 2025 HOLDOUT BASELINES ==========")

for name, column in [
    ("RECURSIVE", "Forecast"),
    ("HISTORICAL_MEDIAN", "Historical_Median"),
]:
    result = metrics(holdout["Units_Sold"], holdout[column])

    print(
        f"{name} | "
        f"MAE={result['MAE']:.4f} | "
        f"RMSE={result['RMSE']:.4f} | "
        f"WAPE={result['WAPE_pct']:.4f}% | "
        f"Bias={result['Bias']:.2f}"
    )

# Report negative targets without modifying the evaluation data.
print("\n========== NEGATIVE TARGET AUDIT ==========")
print("Negative target rows:", int((df["Units_Sold"] < 0).sum()))
print("Zero target rows:", int((df["Units_Sold"] == 0).sum()))
print("Positive target rows:", int((df["Units_Sold"] > 0).sum()))

print("\nNegative targets by origin:")
print(
    df.assign(Negative=df["Units_Sold"] < 0)
      .groupby("Origin")["Negative"]
      .agg(["sum", "count"])
      .to_string()
)
