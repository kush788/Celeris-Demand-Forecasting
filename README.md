# Celeris Demand Forecasting

An advanced demand forecasting project for monthly SKU–region demand, covering data quality assessment, SKU and region standardization, point-in-time feature engineering, rolling-origin model evaluation, and hybrid forecasting.

## Project Overview

This project develops a demand forecasting workflow using historical sales data and product, regional, and external business attributes.

The workflow focuses on:

- Data profiling, cleaning, and validation
- SKU and region normalization
- Data-quality and quantity-anomaly investigations
- Monthly demand feature engineering
- Leakage-aware model development and evaluation
- Recursive forecasting and historical-baseline comparison
- Hybrid forecast selection for established SKU–region pairs
- Cold-start evaluation for previously unseen pairs
- Reproducible final evaluation artifacts

The final evaluation uses three rolling-origin cutoffs and evaluates the following 12 months at each origin.

## Technology Stack

- Python 3.13.0
- pandas and NumPy
- PyArrow
- scikit-learn
- XGBoost
- statsmodels
- pytest
- Matplotlib and Seaborn
- Plotly and Streamlit dependencies

The project metadata supports Python 3.10 and newer. Python 3.13.0 is the environment used for the current project work.

## Project Structure

```text
celeris_demand_forecasting_starter/
│
├── config/
├── data/
│
├── models/
│
├── reports/
│   └── final_evaluation_frozen/
│
├── scripts/
│   ├── rolling_origin_final_policy_backtest.py
│   ├── calibrate_hybrid_threshold.py
│   ├── audit_final_policy_features.py
│   ├── negative_target_metric_sensitivity.py
│   ├── train_final_full_history_model.py
│   ├── forecast_established_pairs_final.py
│   ├── merge_final_forecasts.py
│   └── ...
│
├── src/
│   └── demand_forecasting/
│       ├── cleaning/
│       ├── data/
│       ├── features/
│       ├── models/
│       └── utils/
│
├── tests/
│
├── requirements.txt
├── pyproject.toml
├── README.md
└── .gitignore
```

### Main code areas

| Directory | Responsibility |
|---|---|
| `cleaning/` | Data cleaning, normalization, standardization, anomaly investigation, and validation |
| `data/` | Dataset profiling and schema definitions |
| `features/` | Demand lags, rolling features, and cold-start analysis |
| `models/` | Model training, backtesting, and forecasting |
| `scripts/` | End-to-end experiments, audits, evaluation, and forecast workflows |
| `reports/` | Evaluation results, diagnostics, and documentation |
| `tests/` | Automated project tests |

## Data Preparation

The data preparation workflow includes:

1. Raw dataset profiling and schema inspection.
2. Duplicate record investigation and removal.
3. Missing-value assessment and controlled handling.
4. Date and timestamp validation.
5. SKU and regional label standardization.
6. Monthly key reconciliation and duplicate checks.
7. External feature table validation and joins.
8. Modeling dataset construction.
9. Demand lag and rolling feature generation.

The standardized modeling data contains **598 canonical SKUs across six canonical regions**.

The available historical monthly data spans January 2019 through October 2026.

Data-quality investigations also examine quantity-scaling anomalies, price consistency, stockout semantics, missing-month behavior, and SKU lifecycle attributes. Potential corrections are investigated separately rather than automatically treating every flagged observation as erroneous.

## Feature Engineering

The modeling workflow includes:

- SKU and region identifiers
- Product and business attributes
- Demand lag features
- Rolling demand statistics
- Launch-age information
- Selected lifecycle attributes

Lag and rolling features are constructed using historical information available at the relevant forecast origin.

Features with unresolved point-in-time reliability concerns, including macroeconomic and event information, are excluded from the final evaluation policy. Retrospective end-of-life information and customer/channel attributes are also excluded.

## Modeling and Forecasting

The final evaluation compares three approaches:

1. **Recursive XGBoost:** A global model generates forecasts recursively, using previous predictions when moving through the forecast horizon.
2. **Historical median:** A SKU–region historical median provides a simple benchmark.
3. **Hybrid policy:** Established SKU–region pairs with a historical zero-demand rate at or below 10% use the historical median; other pairs use recursive XGBoost. Cold-start pairs use the recursive approach.

The hybrid policy is evaluated against the individual approaches rather than assumed to be universally superior.

## Rolling-Origin Evaluation

The final evaluation uses three forecast origins:

| Forecast origin | Evaluation period |
|---|---|
| October 2023 | Following 12 months |
| October 2024 | Following 12 months |
| October 2025 | Following 12 months |

At each origin:

- Training data is restricted to observations available through the origin.
- A fresh model is trained.
- Historical SKU–region statistics are calculated from the training period.
- Forecasts are generated recursively across the validation horizon.
- Validation actuals are not used to update recursive forecast features.

### Aggregate established-pair results

The following metrics are calculated over 106,117 established-pair validation rows across all three origins.

| Metric | Recursive XGBoost | Historical median | Hybrid |
|---|---:|---:|---:|
| MAE | 28.89 | 25.10 | **20.54** |
| RMSE | 105.13 | 91.76 | **88.83** |
| WAPE | 59.12% | 51.37% | **42.04%** |

The hybrid policy achieves the lowest aggregate MAE and WAPE, and also the lowest aggregate RMSE among the three approaches.

These are aggregate results across the evaluated origins. Performance varies by origin and pair type.

### Cold-start results

Cold-start pairs are evaluated separately because they have no established SKU–region training history.

Across 1,236 cold-start validation rows, the recursive approach and hybrid policy have the same results:

- MAE: 1,012.26
- RMSE: 1,072.86
- WAPE: 3,972.69%

Cold-start performance remains a significant limitation and requires further investigation.

## Evaluation Artifacts

The frozen final evaluation outputs are stored in:

```text
reports/
└── final_evaluation_frozen/
    ├── rolling_origin_final_policy_predictions.csv
    ├── rolling_origin_final_policy_metrics_by_origin.csv
    ├── rolling_origin_final_policy_pair_metrics.csv
    ├── rolling_origin_final_policy_aggregate_metrics.csv
    ├── rolling_origin_final_policy_metrics.json
    └── SHA256_MANIFEST.csv
```

The SHA-256 manifest records file hashes for integrity verification.

The methodology and evaluation details are documented in:

```text
reports/FINAL_EVALUATION_METHODOLOGY.md
```

## Installation

Clone the repository and move into the project directory.

```bash
git clone <repository-url>
cd celeris_demand_forecasting_starter
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Running the Project

Run the dataset profiling module:

```bash
python -m demand_forecasting.data.profile
```

Run the cleaning workflow:

```bash
python -m demand_forecasting.cleaning.run_cleaning
```

Additional feature engineering, model evaluation, forecasting, and audit workflows are available under `src/demand_forecasting/` and `scripts/`.

Review the relevant script before running it. Some scripts generate or overwrite intermediate datasets and evaluation outputs.

## Testing

Run the automated test suite:

```bash
pytest -q
```


## Interactive Dashboard

The project includes an interactive Streamlit dashboard for exploring historical demand, data quality, anomalies, forecasts, and model evaluation.

### Dashboard views

The dashboard provides five views:

| View | Description |
|---|---|
| Executive Overview | Historical demand KPIs, forecast summaries, demand distribution, and forecast-method composition |
| Data Health | Cleaning statistics, missing-value analysis, data-quality checks, and audit summaries |
| Demand Explorer | Historical demand trends, product-family and regional analysis, and forecast exploration |
| Anomaly Monitor | Quantity-scaling investigations, stockout analysis, and anomaly evidence summaries |
| Forecast & Accuracy | Forecast results, established and cold-start performance, regional accuracy, and forecast-horizon analysis |

### Running the dashboard

Activate the project virtual environment, install the project dependencies, and run:

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

### Dashboard filters

The sidebar supports filtering by:

- Product Family
- SKU
- Region
- Sales Channel
- Customer

Forecasts are generated at SKU-region-month granularity. Customer and sales-channel filters therefore apply to historical demand views, not to the forecast dataset.

The SKU filter includes both historical and forecast-only SKUs so that cold-start forecasts remain accessible.

### Forecast coverage

The final forecast dataset contains 58,219 rows across 3,068 SKU-region pairs, covering November 2026 through May 2028 (19 months).

| Forecast method | Rows |
|---|---:|
| FINAL_XGBOOST_RECURSIVE | 58,102 |
| LAUNCH_AGE_COHORT | 117 |
| **Total** | **58,219** |

### Evaluation metrics displayed

The dashboard reports the frozen rolling-origin evaluation results separately for established and cold-start pairs.

| Pair type | WAPE |
|---|---:|
| Established pairs | 42.04% |
| Cold-start pairs | 3,972.69% |
| Overall | 65.78% |

Cold-start performance is displayed separately because its error is substantially higher than established-pair performance.

The dashboard distinguishes the 12-month rolling-origin evaluation period from the 19-month final forecast horizon.

### Interpretation notes

- Forecast-method composition distinguishes recursive XGBoost forecasts from launch-age cohort forecasts.
- Quantity-scaling flags are investigation candidates, not automatic proof of incorrect source records.
- Strong quantity-scaling evidence and cases requiring individual review are reported separately.
- Forecast accuracy is based on historical backtesting and does not guarantee future operational performance.
- The dashboard reads existing project artifacts and does not require retraining models to display the final forecast and evaluation results.


## Limitations and Future Work

The project identifies several areas requiring further work:

- Improving cold-start forecasting performance
- Investigating quantity-scaling anomalies with additional source evidence
- Improving lifecycle and launch-date reliability
- Assessing external features when reliable publication or announcement timestamps become available
- Evaluating forecast performance across individual products, regions, and demand segments
- Improving forecast uncertainty estimation and operational monitoring

The current evaluation is an offline backtesting exercise. Its results should not be interpreted as a guarantee of production performance.

## Reproducibility

The final evaluation artifacts are preserved separately from working reports. Their SHA-256 hashes are recorded in `SHA256_MANIFEST.csv`.

The frozen artifacts should be treated as the reference results for the documented final evaluation. Experimental scripts and subsequent changes should not overwrite these files.

---

**Project:** Celeris Demand Forecasting  
**Focus:** Monthly SKU–region demand forecasting  
**Modeling approach:** Recursive XGBoost and hybrid historical-baseline policy