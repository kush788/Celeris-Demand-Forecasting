
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    MODELS,
    REPORTS,
)


CUTOFF_DATE = pd.Timestamp("2025-10-01")
RANDOM_STATE = 42

TARGET = "Units_Sold"

CATEGORICAL_COLUMNS = [
    "SKU_ID",
    "Region",
    "Product_Family",
    "Business_Unit",
    "Customer_Name",
    "Sales_Channel",
    "Size_Class",
    "Powertrain_Application",
    "Replaces_SKU",
    "Lifecycle_Status",
]

EXCLUDED_COLUMNS = [
    "Date",
    "Launch_Date",
    "EOL_Date",
    "SKU_Description",
    TARGET,
]

UNKNOWN_CATEGORY = "__UNKNOWN__"


def add_lifecycle_features(df):
    """Convert lifecycle dates into numerical features."""

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])
    df["EOL_Date"] = pd.to_datetime(df["EOL_Date"])

    df["months_since_launch"] = (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )

    df["has_eol_date"] = df["EOL_Date"].notna().astype("int8")

    df["months_to_eol"] = (
        (df["EOL_Date"].dt.year - df["Date"].dt.year) * 12
        + df["EOL_Date"].dt.month
        - df["Date"].dt.month
    )

    df["months_to_eol"] = df["months_to_eol"].fillna(0)

    return df


def prepare_features(df, feature_columns=None, category_levels=None):
    """
    Prepare numerical and categorical features.

    During training, category levels are learned only from
    the training period.

    During validation/inference, the same category levels
    are reused. Unseen values become UNKNOWN_CATEGORY.
    """

    df = add_lifecycle_features(df)

    X = df.drop(
        columns=[
            column
            for column in EXCLUDED_COLUMNS
            if column in df.columns
        ],
        errors="ignore",
    )

    # Remove identifiers that are not model features.
    X = X.drop(
        columns=["Date", "Launch_Date", "EOL_Date"],
        errors="ignore",
    )

    if feature_columns is None:
        feature_columns = X.columns.tolist()

    X = X.reindex(columns=feature_columns)

    if category_levels is None:
        category_levels = {}

        for column in CATEGORICAL_COLUMNS:
            if column not in X.columns:
                continue

            values = (
                X[column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            category_levels[column] = sorted(
                set(values) | {UNKNOWN_CATEGORY}
            )

    for column in CATEGORICAL_COLUMNS:
        if column not in X.columns:
            continue

        levels = category_levels[column]

        values = (
            X[column]
            .astype("string")
            .fillna(UNKNOWN_CATEGORY)
        )

        values = values.where(
            values.isin(levels),
            UNKNOWN_CATEGORY,
        )

        X[column] = pd.Categorical(
            values,
            categories=levels,
        )

    # Ensure all remaining features are numeric.
    for column in X.columns:
        if column not in CATEGORICAL_COLUMNS:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

    return X, feature_columns, category_levels


def main():

    print("\n========== GLOBAL XGBOOST TRAINING ==========")

    print("XGBoost version:", xgb.__version__)

    train_path = (
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    print("\nLoading training data:", train_path)

    df = pd.read_parquet(train_path)

    df["Date"] = pd.to_datetime(df["Date"])

    print("Original rows:", len(df))

    # Strict historical cutoff.
    training = df[
        df["Date"] <= CUTOFF_DATE
    ].copy()

    print("Training cutoff:", CUTOFF_DATE.date())
    print("Training rows:", len(training))
    print(
        "Training dates:",
        training["Date"].min(),
        "to",
        training["Date"].max(),
    )

    if training[TARGET].isna().any():
        raise ValueError(
            "Training target contains missing values."
        )

    # Do not remove negative or zero targets.
    print("\nTarget diagnostics:")
    print(training[TARGET].describe())

    print(
        "Negative targets:",
        int((training[TARGET] < 0).sum()),
    )

    print(
        "Zero targets:",
        int((training[TARGET] == 0).sum()),
    )

    # Prepare model inputs.
    X_train, feature_columns, category_levels = (
        prepare_features(training)
    )

    y_train = training[TARGET].astype(float)

    print("\nFeature count:", len(feature_columns))
    print("Categorical features:", CATEGORICAL_COLUMNS)

    print("\nFeature matrix shape:", X_train.shape)

    print(
        "Remaining missing numerical values:",
        int(X_train.select_dtypes(include=[np.number]).isna().sum().sum()),
    )

    if X_train.select_dtypes(include=["object"]).shape[1] > 0:
        raise ValueError(
            "Object columns remain in the feature matrix."
        )

    # Initial global model.
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        enable_categorical=True,

        n_estimators=700,
        learning_rate=0.04,
        max_depth=8,
        min_child_weight=10,

        subsample=0.85,
        colsample_bytree=0.85,

        reg_alpha=0.1,
        reg_lambda=5.0,

        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining XGBoost model...")

    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    # Save model.
    model_path = MODELS / "global_xgb_backtest.json"

    model.save_model(str(model_path))

    # Save the exact feature and category configuration.
    metadata = {
        "model_type": "XGBRegressor",
        "xgboost_version": xgb.__version__,
        "training_cutoff": str(CUTOFF_DATE.date()),
        "training_rows": int(len(training)),
        "training_start": str(training["Date"].min().date()),
        "training_end": str(training["Date"].max().date()),
        "target": TARGET,
        "feature_columns": feature_columns,
        "categorical_columns": [
            column
            for column in CATEGORICAL_COLUMNS
            if column in feature_columns
        ],
        "category_levels": category_levels,
        "unknown_category": UNKNOWN_CATEGORY,
        "parameters": model.get_params(),
    }

    metadata_path = (
        REPORTS / "global_xgb_backtest_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            default=str,
        )

    print("\n========== TRAINING COMPLETE ==========")

    print("Model saved:", model_path)
    print("Metadata saved:", metadata_path)

    print("\nTraining rows:", len(training))
    print("Features:", len(feature_columns))
    print("Trees:", model.n_estimators)

    print(
        "\nNote: Validation metrics have not been calculated yet."
    )


if __name__ == "__main__":
    main()
