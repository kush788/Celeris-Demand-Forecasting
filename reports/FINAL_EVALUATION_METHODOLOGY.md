# Celeris Demand Forecasting
## Final Evaluation Methodology and Results

**Evaluation status:** Frozen  
**Evaluation policy:** Final policy — no macro, events, retrospective EOL, customer, or channel features  
**Validation design:** Three rolling-origin evaluations  
**Hybrid threshold:** 10% historical zero rate

---

## 1. Executive Summary

This project develops a monthly demand forecasting pipeline for Celeris products across multiple regions and SKU-region combinations.

The final evaluation compares three forecasting approaches:

1. Recursive XGBoost forecasting.
2. Historical median forecasting.
3. A hybrid policy that selects between recursive XGBoost and historical median using historical demand characteristics.

The final hybrid policy achieved an established-pair MAE of 20.54 and WAPE of 42.04%, compared with an MAE of 28.89 and WAPE of 59.12% for recursive XGBoost.

The hybrid policy therefore reduced established-pair MAE by approximately 28.9% relative to recursive XGBoost.

Cold-start combinations remain a significant limitation and are reported separately.

These results describe retrospective rolling-origin evaluation, not guaranteed future production performance.

---

## 2. Evaluation Dataset and Forecasting Scope

The cleaned and standardized training history covers monthly observations from January 2019 through October 2026.

The forecasting data contains SKU-region combinations, with monthly demand as the prediction target.

The final rolling-origin evaluation covers three historical forecast origins:

| Forecast origin | Training cutoff | Validation period |
|---|---|---|
| October 2023 | October 2023 | November 2023 – October 2024 |
| October 2024 | October 2024 | November 2024 – October 2025 |
| October 2025 | October 2025 | November 2025 – October 2026 |

Each origin evaluates the following 12 months.

The evaluation contains:

- Established-pair predictions: 106,117 rows.
- Cold-start predictions: 1,236 rows.
- Total prediction rows: 107,353.

Established pairs have usable historical demand information at the applicable forecast origin. Cold-start pairs do not have the required prior history and are evaluated separately.

---

## 3. Data Preparation and Quality Controls

The preprocessing pipeline includes:

- Record-level duplicate handling.
- Missing-value assessment and treatment.
- Date validation and out-of-scope date handling.
- SKU and region standardization.
- Monthly key validation.
- Demand feature construction.
- Train/test feature compatibility checks.

The cleaned training dataset contains 242,599 rows.

The standardized modeling data contains 598 canonical SKUs and six canonical regions.

Data-quality investigations also examined unusual quantity scaling, negative targets, stockout-related observations, and inconsistencies between quantity, revenue, and price.

Potential source-data corrections were treated as review candidates rather than automatically applied to the official source data.

Negative demand observations were retained in the official evaluation. A separate sensitivity analysis assessed their influence on the reported metrics.

---

## 4. Final Feature Policy

The final evaluation uses a conservative feature policy intended to reduce temporal leakage and dependence on information that may not have been available at forecast time.

The policy excludes:

- Macroeconomic indicators without sufficiently established point-in-time availability.
- Event-derived features without reliable announcement or publication timestamps.
- Retrospective lifecycle and end-of-life fields.
- Customer identity.
- Sales channel.

The final policy explicitly excludes the following feature groups:

| Feature group | Policy |
|---|---|
| Macroeconomic indicators | Excluded |
| Event features | Excluded |
| Retrospective EOL/lifecycle fields | Excluded |
| Customer_Name | Excluded |
| Sales_Channel | Excluded |
| Derived demand history | Retained where point-in-time safe |
| Historical lag and rolling features | Retained after temporal checks |
| months_since_launch | Provisionally retained |

The final policy uses 31 model features, including seven categorical fields.

Native XGBoost handling of missing feature values is used rather than introducing an unsupported imputation assumption.

The derived launch-age feature is retained provisionally and should be checked against source-date reliability before production deployment.

---

## 5. Temporal Validation Design

A rolling-origin evaluation is used instead of relying on a random train/validation split.

At each origin:

1. Training data is restricted to observations available through the origin.
2. Features are constructed using information available at that cutoff.
3. A fresh model is trained for that origin.
4. Predictions are generated for the following 12 months.
5. Predictions are compared with the corresponding actual observations.

### Evaluation sizes

| Origin | Training rows | Validation rows | Established pairs | Cold-start rows |
|---|---:|---:|---:|---:|
| 2023-10 | 135,246 | 35,217 | 34,557 | 660 |
| 2024-10 | 170,463 | 35,951 | 35,471 | 480 |
| 2025-10 | 206,414 | 36,185 | 36,089 | 96 |

Historical lag and rolling features were checked for point-in-time correctness. The audit found zero mismatches in the tested lag and rolling-feature missingness conditions.

The rolling-origin design provides a more realistic retrospective assessment of forecasting behavior across different historical periods.

---

## 6. Forecasting Approaches

### 6.1 Recursive XGBoost

XGBoost is used as the global forecasting model.

It learns demand relationships across SKU-region combinations using the selected numerical and categorical features.

For multi-step forecasting, predictions are generated recursively. Forecasted values are used to update the relevant demand-history features for subsequent forecast months.

Recursive forecasting is flexible but can accumulate errors over longer horizons.

### 6.2 Historical Median

The historical median provides a statistical baseline based on the available demand history.

It is useful for combinations with intermittent or highly sparse demand, where a recursive model may produce unstable forecasts.

The median is calculated using historical training observations available at the applicable forecast origin.

### 6.3 Hybrid Policy

The final policy combines the two approaches using a historical zero-rate threshold of 10%.

For established SKU-region combinations:

- If historical zero rate is less than or equal to 10%, use the historical median.
- Otherwise, use recursive XGBoost.

The zero rate and historical median are calculated using information available at the forecast origin.

The routing decision is therefore based on historical information rather than future validation outcomes.

Cold-start combinations use the recursive forecast path because the historical information required by the established-pair routing rule is unavailable.

The 10% threshold was retained after threshold calibration. A 12.5% threshold produced only a negligible difference on the held-out origin, so the conservative 10% policy was retained.

---

## 7. Evaluation Metrics

The final evaluation reports:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **WAPE:** Weighted Absolute Percentage Error.
- **Bias:** Sum of signed forecast errors, using the evaluation convention in the backtest implementation.

MAE measures average absolute error.

RMSE penalizes larger errors more heavily.

WAPE expresses total absolute error relative to total absolute actual demand. It can become very large when actual demand is small relative to the absolute forecast errors.

Bias indicates the direction and magnitude of aggregate signed error. Positive and negative bias should be interpreted using the sign convention implemented in the evaluation code.

---

## 8. Final Aggregate Results

### 8.1 Established SKU-region combinations

| Method | Rows | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
| Recursive XGBoost | 106,117 | 28.89 | 105.13 | 59.12% |
| Hybrid | 106,117 | **20.54** | **88.83** | **42.04%** |
| Historical median | 106,117 | 25.10 | 91.76 | 51.37% |

The hybrid policy achieves:

- Approximately 28.9% lower MAE than recursive XGBoost.
- Approximately 15.5% lower RMSE than recursive XGBoost.
- Approximately 17.1 percentage points lower WAPE than recursive XGBoost.
- Approximately 18.2% lower MAE than historical median.

The hybrid provides the strongest aggregate established-pair results among the three evaluated approaches.

### 8.2 Cold-start combinations

| Method | Rows | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
| Recursive XGBoost | 1,236 | 1,012.26 | 1,072.86 | 3,972.69% |
| Hybrid | 1,236 | 1,012.26 | 1,072.86 | 3,972.69% |

The hybrid does not improve cold-start performance because these combinations do not qualify for the established-pair median-routing rule.

The very high WAPE indicates that cold-start demand is a difficult forecasting segment and should not be hidden inside established-pair performance claims.

---

## 9. Origin-Level Performance

The established-pair results vary across forecast origins.

| Origin | Method | MAE | RMSE | WAPE |
|---|---|---:|---:|---:|
| 2023-10 | Recursive | 23.02 | 81.09 | 47.10% |
| 2023-10 | Hybrid | 20.30 | 73.01 | 41.53% |
| 2023-10 | Historical median | 25.45 | 78.88 | 52.07% |
| 2024-10 | Recursive | 25.54 | 105.25 | 51.37% |
| 2024-10 | Hybrid | 19.91 | 99.68 | 40.06% |
| 2024-10 | Historical median | 25.65 | 104.82 | 51.60% |
| 2025-10 | Recursive | 37.80 | 123.76 | 78.73% |
| 2025-10 | Hybrid | 21.40 | 91.28 | 44.57% |
| 2025-10 | Historical median | 24.22 | 89.45 | 50.46% |

The hybrid has the lowest MAE and WAPE at all three origins.

However, historical median has slightly lower RMSE than hybrid at the 2025-10 origin. This illustrates why multiple metrics and origin-level results should be reported rather than relying only on aggregate MAE.

---

## 10. Negative Target Sensitivity

Negative target values were retained in the official evaluation because they are present in the source data.

Among established validation rows:

- Established rows: 106,117.
- Negative actual observations: 226.
- Negative observation share: approximately 0.213%.
- Sum of negative actual units: -12,072.

A sensitivity analysis excluded negative actual observations from metric calculation without changing the underlying forecasts.

| Method | MAE with negatives | MAE without negatives | WAPE with negatives | WAPE without negatives |
|---|---:|---:|---:|---:|
| Recursive | 28.89 | 28.69 | 59.12% | 58.74% |
| Hybrid | 20.54 | 20.37 | 42.04% | 41.69% |
| Historical median | 25.10 | 24.96 | 51.37% | 51.09% |

The ranking remains unchanged after excluding negative observations.

Negative Units_Sold and Revenue_USD values are compatible with return or credit-adjustment-like records, but the available data does not establish their transaction type conclusively.

Therefore, negative observations are retained and documented rather than automatically removed or converted to zero.

---

## 11. Limitations and Risks

### Cold-start forecasting

Cold-start combinations have substantially higher errors than established combinations.

A dedicated cold-start strategy may be required, potentially using product-family, region, business-unit, or other reliable prior information.

### Intermittent demand

Many SKU-region combinations exhibit sparse or zero-heavy demand.

The hybrid policy helps address this behavior, but it does not eliminate intermittent-demand uncertainty.

### Forecast horizon

Recursive forecasts can accumulate error across forecast months. Performance should be monitored by forecast horizon, not only as a 12-month aggregate.

### Source-data anomalies

Potential quantity-scaling anomalies and unusual observations require business validation before any source correction is applied.

### Feature availability

Launch dates and other retained attributes should be checked for actual availability at the forecast origin.

### Generalization

Three rolling origins provide useful historical evidence but do not guarantee future performance under changing business conditions.

---

## 12. Final Evaluation Artifacts

The verified evaluation artifacts are preserved in:

`reports/final_evaluation_frozen/`

The frozen directory contains:

| File | Purpose |
|---|---|
| rolling_origin_final_policy_predictions.csv | Row-level predictions |
| rolling_origin_final_policy_metrics_by_origin.csv | Origin-level metrics |
| rolling_origin_final_policy_pair_metrics.csv | SKU-region-level metrics |
| rolling_origin_final_policy_aggregate_metrics.csv | Aggregate metrics |
| rolling_origin_final_policy_metrics.json | Evaluation configuration and summary |
| SHA256_MANIFEST.csv | SHA-256 integrity manifest |

The prediction file contains 107,353 rows.

The JSON summary and both aggregate and origin-level CSV reports passed consistency checks against one another.

The prediction row count also matched the expected total.

The frozen artifacts should be treated as the reference evidence for this evaluation.

---

## 13. Conclusion

The final rolling-origin evaluation demonstrates that the hybrid forecasting policy outperforms recursive XGBoost and historical median on aggregate established-pair MAE and WAPE.

The results support using demand-history characteristics to choose between a recursive machine-learning forecast and a robust historical baseline.

The evaluation also identifies cold-start forecasting, intermittent demand, data anomalies, and point-in-time feature availability as important areas for further work.

The final model policy is therefore a promising forecasting approach for established SKU-region combinations, with explicit limitations for cold-start cases.

**Final reported established-pair result: Hybrid MAE 20.54 and WAPE 42.04%.**
