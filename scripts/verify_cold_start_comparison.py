import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

launch = pd.read_csv("reports/cold_start_validation_predictions.csv")
peer = pd.read_csv("reports/cold_start_fallback_predictions.csv")

keys = ["Date", "SKU_ID", "Region"]

launch["Date"] = pd.to_datetime(launch["Date"])
peer["Date"] = pd.to_datetime(peer["Date"])

comparison = launch[
    keys + ["Units_Sold", "Units_Sold_Forecast"]
].merge(
    peer[keys + ["Units_Sold", "Peer_Median_Fallback"]],
    on=keys,
    how="outer",
    indicator=True,
    validate="one_to_one",
    suffixes=("_launch", "_peer")
)

print("\n========== ROW MATCH VALIDATION ==========")
print(comparison["_merge"].value_counts().to_string())

if not (comparison["_merge"] == "both").all():
    raise RuntimeError("Validation keys do not match.")

if not np.allclose(
    comparison["Units_Sold_launch"],
    comparison["Units_Sold_peer"],
    equal_nan=True
):
    raise RuntimeError("Actual demand values do not match.")

actual = comparison["Units_Sold_launch"].to_numpy(dtype=float)

def metrics(prediction):
    error = prediction - actual
    denominator = np.abs(actual).sum()

    return {
        "Rows": len(actual),
        "MAE": mean_absolute_error(actual, prediction),
        "RMSE": np.sqrt(mean_squared_error(actual, prediction)),
        "WAPE_pct": np.abs(error).sum() / denominator * 100,
        "Bias": error.sum(),
        "Bias_pct": error.sum() / denominator * 100,
    }

results = pd.DataFrame({
    "Launch_Age_Cohort": metrics(
        comparison["Units_Sold_Forecast"].to_numpy(dtype=float)
    ),
    "Peer_Median": metrics(
        comparison["Peer_Median_Fallback"].to_numpy(dtype=float)
    ),
})

print("\n========== VERIFIED METHOD COMPARISON ==========")
print(results.to_string())

print("\n========== KEY VALIDATION ==========")
print("Unique keys:", comparison[keys].drop_duplicates().shape[0])
print("Duplicate launch keys:", launch.duplicated(keys).sum())
print("Duplicate peer keys:", peer.duplicated(keys).sum())
