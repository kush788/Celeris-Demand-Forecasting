import pandas as pd
import numpy as np

FILES = {
    "Baseline": "reports/global_xgb_recursive_backtest.csv",
    "Experimental_10X": "reports/global_xgb_recursive_backtest_experimental_10x.csv",
    "BSS036_Experimental": "reports/global_xgb_recursive_backtest_bss036_experimental.csv",
}

# Map each SKU to its product family.
base = pd.read_parquet("data/processed/train_modeling_base.parquet")

sku_family = (
    base[["SKU_ID", "Product_Family"]]
    .dropna()
    .drop_duplicates()
)

conflicts = sku_family.groupby("SKU_ID")["Product_Family"].nunique()
conflicts = conflicts[conflicts > 1]

if len(conflicts):
    raise ValueError(
        f"Some SKUs map to multiple product families: {conflicts.index.tolist()[:10]}"
    )

sku_family = sku_family.drop_duplicates("SKU_ID")

results = []

for model, path in FILES.items():
    df = pd.read_csv(path)

    df = df.merge(sku_family, on="SKU_ID", how="left")

    missing = df["Product_Family"].isna().sum()
    if missing:
        raise ValueError(f"{model}: {missing} rows have no Product_Family mapping")

    df["Error"] = df["Forecast"] - df["Units_Sold"]
    df["AbsError"] = df["Error"].abs()
    df["SquaredError"] = df["Error"] ** 2

    grouped = df.groupby("Product_Family").agg(
        Rows=("Units_Sold", "size"),
        Actual_Total=("Units_Sold", "sum"),
        Forecast_Total=("Forecast", "sum"),
        MAE=("AbsError", "mean"),
        Mean_Squared_Error=("SquaredError", "mean"),
        Absolute_Error=("AbsError", "sum"),
        Bias=("Error", "sum"),
    )

    grouped["RMSE"] = np.sqrt(grouped["Mean_Squared_Error"])
    grouped["WAPE_pct"] = np.where(
        grouped["Actual_Total"] != 0,
        100 * grouped["Absolute_Error"] / grouped["Actual_Total"],
        np.nan,
    )
    grouped["Bias_pct"] = np.where(
        grouped["Actual_Total"] != 0,
        100 * grouped["Bias"] / grouped["Actual_Total"],
        np.nan,
    )

    grouped["Model"] = model
    results.append(grouped.reset_index())

final = pd.concat(results, ignore_index=True)

print("\n========== PRODUCT-FAMILY MODEL PERFORMANCE ==========")

for metric in ["MAE", "RMSE", "WAPE_pct", "Bias_pct"]:
    print(f"\n--- {metric} ---")
    print(
        final.pivot(
            index="Product_Family",
            columns="Model",
            values=metric,
        ).round(2).to_string()
    )

final.to_csv(
    "reports/product_family_experiment_comparison.csv",
    index=False,
)

print("\nSaved: reports/product_family_experiment_comparison.csv")
print("\nProduct families:", final["Product_Family"].nunique())
