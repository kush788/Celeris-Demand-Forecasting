from pathlib import Path

source_path = Path("scripts/rolling_origin_strict_backtest.py")
target_path = Path("scripts/rolling_origin_final_policy_backtest.py")

source = source_path.read_text(encoding="utf-8")

old_import = '''from demand_forecasting.models.train_global_model import (
    prepare_features,
    RANDOM_STATE,
)'''

new_import = '''from demand_forecasting.models.train_global_model import RANDOM_STATE'''

if old_import not in source:
    raise RuntimeError("Could not locate the expected training import.")

source = source.replace(old_import, new_import, 1)

helper = '''

# Final point-in-time-safe feature preparation.
STRICT_CATEGORICAL_COLUMNS = [
    "SKU_ID",
    "Region",
    "Product_Family",
    "Business_Unit",
    "Size_Class",
    "Powertrain_Application",
    "Replaces_SKU",
]

UNKNOWN_CATEGORY = "__UNKNOWN__"


def prepare_features(df, feature_columns=None, category_levels=None):
    """
    Prepare features without recreating retrospective EOL fields.

    Only months_since_launch is derived from lifecycle dates.
    Customer and channel attributes are deliberately excluded.
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"])

    df["months_since_launch"] = (
        (df["Date"].dt.year - df["Launch_Date"].dt.year) * 12
        + df["Date"].dt.month
        - df["Launch_Date"].dt.month
    )

    excluded = [
        "Date",
        "Launch_Date",
        "EOL_Date",
        "SKU_Description",
        TARGET,
        "Customer_Name",
        "Sales_Channel",
        "Lifecycle_Status",
        "has_eol_date",
        "months_to_eol",
    ]

    X = df.drop(columns=excluded, errors="ignore")

    if feature_columns is None:
        feature_columns = X.columns.tolist()

    X = X.reindex(columns=feature_columns)

    if category_levels is None:
        category_levels = {}

        for column in STRICT_CATEGORICAL_COLUMNS:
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

    for column in STRICT_CATEGORICAL_COLUMNS:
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

    for column in X.columns:
        if column not in STRICT_CATEGORICAL_COLUMNS:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

    return X, feature_columns, category_levels

'''

anchor = "HYBRID_ZERO_THRESHOLD = 0.10\n"

if "def prepare_features(df, feature_columns=None, category_levels=None):" in source:
    raise RuntimeError("Feature preparation function already exists.")

if anchor not in source:
    raise RuntimeError("Could not locate the constants insertion point.")

source = source.replace(anchor, anchor + helper, 1)

old_exclusion = '''    excluded_features = (
        macro_features |
        lifecycle_features |
        event_features
    )'''

new_exclusion = '''    customer_channel_features = {
        "Customer_Name",
        "Sales_Channel",
    }

    excluded_features = (
        macro_features |
        lifecycle_features |
        event_features |
        customer_channel_features
    )'''

if old_exclusion not in source:
    raise RuntimeError("Could not locate the strict exclusion block.")

source = source.replace(old_exclusion, new_exclusion, 1)

# Keep every output separate from the earlier strict experiment.
source = source.replace(
    "rolling_origin_strict_",
    "rolling_origin_final_policy_",
)

source = source.replace(
    "STRICT_NO_UNVERIFIED_MACRO_EVENTS_OR_RETROSPECTIVE_EOL",
    "FINAL_POLICY_NO_MACRO_EVENTS_RETROSPECTIVE_EOL_CUSTOMER_CHANNEL",
)

target_path.write_text(source, encoding="utf-8")

print("Created:", target_path)
print("Original strict backtest remains unchanged.")
print("Original final model and forecast remain untouched.")
