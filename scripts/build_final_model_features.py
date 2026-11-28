import json
import pandas as pd

from demand_forecasting.features.build_demand_lags import build_calendar_lags

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS,
)

print("\n========== FINAL MODEL FEATURE BUILD ==========")

train = pd.read_parquet(
    DATA_PROCESSED / "train_modeling_base_bss036_experimental.parquet"
)

test = pd.read_parquet(
    DATA_PROCESSED / "test_modeling_base.parquet"
)

train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

print("Experimental training rows:", len(train))
print("Test rows:", len(test))

# Build features without calling the original builder's main().
train_features, test_features = build_calendar_lags(train, test)

keys = ["Date", "SKU_ID", "Region"]

# Validate row counts and grain.
assert len(train_features) == len(train)
assert len(test_features) == len(test)

assert not train_features.duplicated(keys).any()
assert not test_features.duplicated(keys).any()

# Validate feature compatibility.
train_columns = set(train_features.columns) - {"Units_Sold"}
test_columns = set(test_features.columns)

if train_columns != test_columns:
    raise ValueError(
        "Training/test feature columns do not match."
    )

# Verify BSS-036 corrected historical value and its next-month lag.
bss = train_features[
    (train_features["SKU_ID"] == "BSS-036")
    & (train_features["Region"] == "Asia Pacific")
    & (train_features["Date"].isin([
        pd.Timestamp("2025-10-01"),
        pd.Timestamp("2025-11-01"),
    ]))
].sort_values("Date")

print("\n========== BSS-036 CORRECTION CHECK ==========")
print(
    bss[
        ["Date", "Units_Sold", "demand_lag_1",
         "demand_rolling_mean_3"]
    ].to_string(index=False)
)

october = bss[bss["Date"] == pd.Timestamp("2025-10-01")]
november = bss[bss["Date"] == pd.Timestamp("2025-11-01")]

if len(october) != 1 or len(november) != 1:
    raise ValueError("Could not locate BSS-036 October/November rows.")

if float(october.iloc[0]["Units_Sold"]) != 67:
    raise ValueError("BSS-036 October correction is not 67.")

if float(november.iloc[0]["demand_lag_1"]) != 67:
    raise ValueError("Corrected BSS-036 value did not flow into November lag.")

# Save under new filenames. Do not overwrite standard feature files.
train_output = (
    DATA_PROCESSED / "train_demand_features_final_bss036.parquet"
)

test_output = (
    DATA_PROCESSED / "test_demand_features_final_bss036.parquet"
)

train_features.to_parquet(train_output, index=False)
test_features.to_parquet(test_output, index=False)

report = {
    "training_rows": len(train_features),
    "test_rows": len(test_features),
    "training_start": str(train_features["Date"].min().date()),
    "training_end": str(train_features["Date"].max().date()),
    "test_start": str(test_features["Date"].min().date()),
    "test_end": str(test_features["Date"].max().date()),
    "training_duplicate_keys": int(train_features.duplicated(keys).sum()),
    "test_duplicate_keys": int(test_features.duplicated(keys).sum()),
    "feature_count": len(train_columns) - 1,
    "bss036_october_units": float(october.iloc[0]["Units_Sold"]),
    "bss036_november_lag_1": float(november.iloc[0]["demand_lag_1"]),
    "outputs": [str(train_output), str(test_output)],
}

with open(
    REPORTS / "final_model_feature_build_bss036.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(report, file, indent=4)

print("\n========== FEATURE BUILD VALIDATION ==========")
print(json.dumps(report, indent=4))
print("\nFinal-model feature datasets saved successfully.")
