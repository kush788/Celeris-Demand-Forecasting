
import json
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS

KEYS = ["Date", "SKU_ID", "Region"]


def main():
    train_path = DATA_PROCESSED / "train_modeling_base.parquet"
    test_path = DATA_PROCESSED / "test_modeling_base.parquet"

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    print("\n========== SAVED MODELING BASE VALIDATION ==========")

    # 1. Row counts
    print("\n--- ROW COUNTS ---")
    print("Training:", len(train))
    print("Test:", len(test))

    assert len(train) == 242599
    assert len(test) == 58219

    # 2. Key integrity
    print("\n--- KEY INTEGRITY ---")

    for name, df in [("Training", train), ("Test", test)]:
        duplicates = df.duplicated(KEYS).sum()
        missing_keys = df[KEYS].isna().sum().to_dict()

        print(f"\n{name}:")
        print("Duplicate keys:", duplicates)
        print("Missing key values:", missing_keys)

        assert duplicates == 0
        assert df[KEYS].notna().all().all()

    # 3. Feature compatibility
    print("\n--- FEATURE COMPATIBILITY ---")

    train_features = set(train.columns) - {"Units_Sold"}
    test_features = set(test.columns)

    print("Training features:", len(train_features))
    print("Test features:", len(test_features))
    print("Train-only:", sorted(train_features - test_features))
    print("Test-only:", sorted(test_features - train_features))

    assert train_features == test_features

    # 4. Target validation
    print("\n--- TARGET ---")
    print("Missing targets:", train["Units_Sold"].isna().sum())
    print("Negative targets:", (train["Units_Sold"] < 0).sum())
    print("Zero targets:", (train["Units_Sold"] == 0).sum())

    assert train["Units_Sold"].notna().all()

    # 5. Event features
    event_columns = [
        c for c in train.columns if c.startswith("event_")
    ]

    print("\n--- EVENT FEATURES ---")
    print("Event feature count:", len(event_columns))

    for column in event_columns:
        print(
            column,
            "| train nonzero:", int((train[column] > 0).sum()),
            "| test nonzero:", int((test[column] > 0).sum()),
        )

    # 6. Macro missing values
    macro_columns = [
        "ISM_Manufacturing_PMI",
        "Auto_Production_YoY_Pct",
        "Vehicle_Inventory_Days",
        "Raw_Material_Cost_Index",
        "New_Vehicle_Orders_Index",
        "Industrial_Util_Rate_Pct",
        "Fuel_Price_Index",
        "EV_Adoption_Index",
    ]

    print("\n--- MACRO MISSING VALUES ---")

    for column in macro_columns:
        print(
            column,
            "| train:", int(train[column].isna().sum()),
            "| test:", int(test[column].isna().sum()),
        )

    # 7. Date coverage
    print("\n--- DATE COVERAGE ---")
    print("Training:", train["Date"].min(), "to", train["Date"].max())
    print("Test:", test["Date"].min(), "to", test["Date"].max())

    # 8. Save validation report
    report = {
        "status": "PASSED",
        "training_rows": len(train),
        "test_rows": len(test),
        "training_duplicate_keys": int(train.duplicated(KEYS).sum()),
        "test_duplicate_keys": int(test.duplicated(KEYS).sum()),
        "feature_count": len(train_features),
        "event_feature_count": len(event_columns),
        "training_missing_targets": int(train["Units_Sold"].isna().sum()),
    }

    with open(
        REPORTS / "modeling_base_validation.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=4)

    print("\nAll saved-file validation checks passed.")


if __name__ == "__main__":
    main()
