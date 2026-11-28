import json
import xgboost as xgb
import pandas as pd

from demand_forecasting.models.train_global_model import prepare_features
from demand_forecasting.utils.paths import DATA_PROCESSED, MODELS, REPORTS


MODEL_NAME = "global_xgb_final_bss036"

PARAMETERS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_estimators": 700,
    "learning_rate": 0.04,
    "max_depth": 8,
    "min_child_weight": 10,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 5,
    "random_state": 42,
    "n_jobs": -1,
}


def main():
    print("\n========== FINAL FULL-HISTORY MODEL TRAINING ==========")

    train = pd.read_parquet(
        DATA_PROCESSED / "train_demand_features_final_bss036.parquet"
    )

    test = pd.read_parquet(
        DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
    )

    train["Date"] = pd.to_datetime(train["Date"])
    test["Date"] = pd.to_datetime(test["Date"])

    # Final model uses the complete corrected historical dataset.
    if train["Units_Sold"].isna().any():
        raise ValueError("Training target contains missing values.")

    if not (train["Date"].max() == pd.Timestamp("2026-10-01")):
        raise ValueError("Unexpected training end date.")

    print("Training rows:", len(train))
    print("Training period:", train["Date"].min(), "to", train["Date"].max())
    print("Test rows:", len(test))

    # Learn feature columns and category levels from full training history.
    X_train, feature_columns, category_levels = prepare_features(train)

    y_train = train["Units_Sold"].astype(float)

    # Validate test feature compatibility using training category levels.
    X_test, _, _ = prepare_features(
        test,
        feature_columns=feature_columns,
        category_levels=category_levels,
    )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training/test feature columns do not match.")

    if X_train.shape[1] != len(feature_columns):
        raise ValueError("Unexpected training feature count.")

    print("\n========== FEATURE VALIDATION ==========")
    print("Feature count:", len(feature_columns))
    print("Training matrix:", X_train.shape)
    print("Test matrix:", X_test.shape)
    print("Categorical columns:", len(category_levels))

    print("\n========== TARGET PROFILE ==========")
    print(y_train.describe().to_string())
    print("Negative targets:", int((y_train < 0).sum()))
    print("Zero targets:", int((y_train == 0).sum()))

    print("\n========== FITTING XGBOOST ==========")

    model = xgb.XGBRegressor(**PARAMETERS)
    model.fit(X_train, y_train, verbose=False)

    model_path = MODELS / f"{MODEL_NAME}.json"
    metadata_path = REPORTS / f"{MODEL_NAME}_metadata.json"

    model.save_model(model_path)

    metadata = {
        "model_type": "XGBRegressor",
        "experiment": "final_full_history_bss036_single_record_correction",
        "xgboost_version": xgb.__version__,
        "training_start": str(train["Date"].min().date()),
        "training_end": str(train["Date"].max().date()),
        "training_rows": int(len(train)),
        "target": "Units_Sold",
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "category_levels": category_levels,
        "parameters": PARAMETERS,
        "training_target": {
            "mean": float(y_train.mean()),
            "median": float(y_train.median()),
            "minimum": float(y_train.min()),
            "maximum": float(y_train.max()),
            "negative_rows": int((y_train < 0).sum()),
            "zero_rows": int((y_train == 0).sum()),
        },
        "correction_applied": {
            "record_id": "CEL-0015030",
            "sku_id": "BSS-036",
            "region": "Asia Pacific",
            "date": "2025-10-01",
            "original_units": 6700,
            "experimental_units": 67,
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== FINAL MODEL SUMMARY ==========")
    print("Model:", model_path)
    print("Metadata:", metadata_path)
    print("Training rows:", len(train))
    print("Features:", len(feature_columns))
    print("XGBoost version:", xgb.__version__)
    print("\nModel training completed successfully.")


if __name__ == "__main__":
    main()
