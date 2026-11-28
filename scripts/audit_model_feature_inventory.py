import json

from demand_forecasting.utils.paths import REPORTS

path = REPORTS / "global_xgb_backtest_metadata.json"

with open(path, encoding="utf-8") as file:
    metadata = json.load(file)

print("\n========== MODEL FEATURE INVENTORY ==========")

print("Training cutoff:", metadata["training_cutoff"])
print("Training rows:", metadata["training_rows"])
print("Feature count:", len(metadata["feature_columns"]))

print("\n========== FEATURE COLUMNS ==========")

for index, column in enumerate(metadata["feature_columns"], start=1):
    print(f"{index:02d}. {column}")

print("\n========== CATEGORICAL COLUMNS ==========")

for column in metadata["categorical_columns"]:
    print(column)

print("\n========== MODEL PARAMETERS ==========")

for key, value in metadata["parameters"].items():
    if key in [
        "n_estimators",
        "learning_rate",
        "max_depth",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
        "objective",
    ]:
        print(f"{key}: {value}")

