
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, DATA_RAW


def main():
    macro = pd.read_parquet(
        DATA_PROCESSED / "macro_monthly.parquet"
    )

    events = pd.read_parquet(
        DATA_PROCESSED / "events_monthly.parquet"
    )

    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    test = pd.read_csv(DATA_RAW / "test.csv")

    print("\n========== EXTERNAL TABLE VALIDATION ==========")

    # 1. Macro validation
    print("\n--- MACRO ---")
    macro["Date"] = pd.to_datetime(macro["Date"])

    print("Rows:", len(macro))
    print("Unique months:", macro["Date"].nunique())
    print("Duplicate dates:", macro["Date"].duplicated().sum())
    print("Date range:", macro["Date"].min(), "to", macro["Date"].max())
    print("Missing values:")
    print(macro.isna().sum().to_string())

    # 2. Event validation
    print("\n--- EVENTS ---")
    events["Month"] = pd.to_datetime(events["Month"])

    print("Rows:", len(events))
    print("Unique events:", events["Event_ID"].nunique())
    print("Duplicate event-month keys:", events.duplicated(
        ["Event_ID", "Month"]
    ).sum())
    print("Date range:", events["Month"].min(), "to", events["Month"].max())

    print("\nEvents by scope:")
    print(events["Scope_Type"].value_counts().to_string())

    # 3. Compare date coverage
    train_months = pd.to_datetime(train["Date"]).dt.to_period("M")
    test_months = pd.to_datetime(test["Date"]).dt.to_period("M")
    macro_months = macro["Date"].dt.to_period("M")

    print("\n--- DATE COVERAGE ---")
    print(
        "Training months:",
        train_months.min(), "to", train_months.max()
    )
    print(
        "Test months:",
        test_months.min(), "to", test_months.max()
    )
    print(
        "Macro months:",
        macro_months.min(), "to", macro_months.max()
    )

    missing_macro_train = set(train_months.unique()) - set(macro_months)
    missing_macro_test = set(test_months.unique()) - set(macro_months)

    print("Training months without macro:", sorted(missing_macro_train))
    print("Test months without macro:", sorted(missing_macro_test))

    # 4. EV-052 validation
    print("\n--- EV-052 ---")
    ev052 = events[events["Event_ID"] == "EV-052"]

    if not ev052.empty:
        print("First month:", ev052["Month"].min())
        print("Last month:", ev052["Month"].max())
        print("Number of months:", len(ev052))
    else:
        print("EV-052 not found!")

    # 5. Final assertions
    assert macro["Date"].is_unique, "Duplicate macro dates found"
    assert not events.duplicated(["Event_ID", "Month"]).any()
    assert len(macro) == macro["Date"].nunique()
    assert missing_macro_train == set()
    assert missing_macro_test == set()

    print("\nAll external table validation checks passed.")


if __name__ == "__main__":
    main()
