import pandas as pd
from pathlib import Path

metrics_path = Path("reports/customer_channel_experiment_metrics.csv")
aggregate_path = Path("reports/customer_channel_experiment_aggregate.csv")

metrics = pd.read_csv(metrics_path)
aggregate = pd.read_csv(aggregate_path)

baseline = "A_BASELINE_NO_CUSTOMER_CHANNEL"

rows = metrics[
    (metrics["Pair_Type"] == "ESTABLISHED") &
    (metrics["Method"] == "HYBRID")
].copy()

baseline_rows = rows[rows["Variant"] == baseline][
    ["Origin", "MAE", "RMSE", "WAPE_pct"]
].rename(columns={
    "MAE": "Baseline_MAE",
    "RMSE": "Baseline_RMSE",
    "WAPE_pct": "Baseline_WAPE_pct",
})

comparison = rows.merge(baseline_rows, on="Origin")

comparison["MAE_Change_pct"] = (
    (comparison["MAE"] / comparison["Baseline_MAE"]) - 1
) * 100

comparison.to_csv(
    "reports/customer_channel_origin_comparison.csv",
    index=False
)

report = """
CUSTOMER / CHANNEL FEATURE ABLATION DECISION
=============================================

Experiment:
Four configurations evaluated across three rolling origins:
2023-10, 2024-10, 2025-10.

Decision:
Exclude Customer_Name and Sales_Channel from the strict forecasting
feature set.

Reason:
1. Customer_Name provides only a marginal and inconsistent improvement.
2. Sales_Channel provides no consistent improvement.
3. Both attributes together slightly worsen aggregate established-pair MAE.
4. Both are carried-forward/static attributes whose future availability
   cannot be fully established from the available data.

Selected configuration:
A_BASELINE_NO_CUSTOMER_CHANNEL

Selected established-pair hybrid MAE:
20.433318

Selected feature count:
33

Important:
This is a feature-selection decision based on rolling-origin backtesting.
It does not modify the final trained model or forecast.
"""

Path("reports/customer_channel_feature_decision.txt").write_text(
    report.strip() + "\n",
    encoding="utf-8"
)

print("Feature decision report saved.")
print("Origin comparison saved.")
print(comparison[
    ["Variant", "Origin", "MAE", "Baseline_MAE", "MAE_Change_pct"]
].to_string(index=False))
