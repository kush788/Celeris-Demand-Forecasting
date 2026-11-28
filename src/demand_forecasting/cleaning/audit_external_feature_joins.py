
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, DATA_PROCESSED


def main():
    macro = pd.read_csv(DATA_RAW / "macro_indicators.csv")
    events = pd.read_csv(DATA_RAW / "events_calendar.csv")
    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    # --------------------------------------------------
    # 1. Macro duplicate-month investigation
    # --------------------------------------------------
    macro["Month_Key"] = pd.to_datetime(
        macro["Date"], errors="coerce"
    ).dt.to_period("M")

    print("\n========== MACRO DUPLICATE INVESTIGATION ==========")

    duplicate_mask = macro.duplicated(
        "Month_Key", keep=False
    )

    print("\nDuplicate month rows:")
    if duplicate_mask.any():
        print(
            macro.loc[duplicate_mask]
            .sort_values("Month_Key")
            .to_string(index=False)
        )
    else:
        print("None")

    print("\nMissing months in macro coverage:")
    expected = pd.period_range(
        "2019-01", "2028-05", freq="M"
    )
    actual = set(macro["Month_Key"].dropna())
    missing_months = sorted(set(expected) - actual)

    print(missing_months if missing_months else "None")

    print("\nDuplicate month count:", macro["Month_Key"].duplicated().sum())

    # --------------------------------------------------
    # 2. Event scope investigation
    # --------------------------------------------------
    print("\n========== EVENT SCOPE INVESTIGATION ==========")

    for column in ["Scope_Type", "Scope_Value", "Event_Type"]:
        print(f"\nUnique {column} values:")
        print(
            events[column]
            .fillna("<MISSING>")
            .value_counts()
            .to_string()
        )

    # --------------------------------------------------
    # 3. Compare event scope values with sales dimensions
    # --------------------------------------------------
    print("\n========== EVENT / SALES DIMENSION MATCHING ==========")

    dimensions = {
        "Region": set(train["Region"].dropna().astype(str).str.strip()),
        "Product_Family": set(
            train["Product_Family"].dropna().astype(str).str.strip()
        ),
        "Sales_Channel": set(
            train["Sales_Channel"].dropna().astype(str).str.strip()
        ),
        "Customer_Name": set(
            train["Customer_Name"].dropna().astype(str).str.strip()
        ),
    }

    for scope_type, dimension in [
        ("Region", "Region"),
        ("Product_Family", "Product_Family"),
        ("Channel", "Sales_Channel"),
    ]:
        values = set(
            events.loc[
                events["Scope_Type"] == scope_type,
                "Scope_Value"
            ].dropna().astype(str).str.strip()
        )

        print(f"\n{scope_type} scope:")
        print("Event values:", sorted(values))
        print("Matched:", sorted(values & dimensions[dimension]))
        print("Unmatched:", sorted(values - dimensions[dimension]))

    print("\nCustomer-scoped events:")
    customer_events = events.loc[
        events["Scope_Type"] == "Customer",
        ["Event_ID", "Start_Date", "End_Date", "Scope_Value", "Description"]
    ]

    for row in customer_events.itertuples(index=False):
        # Customer scope values use: Customer Name | Region
        parts = [part.strip() for part in row.Scope_Value.split("|")]

        customer = parts[0]
        region = parts[1] if len(parts) > 1 else None

        print(f"\nEvent: {row.Event_ID}")
        print("Customer:", customer)
        print("Customer found in sales:", customer in dimensions["Customer_Name"])
        print("Region:", region)
        print("Region found in sales:", region in dimensions["Region"])

    print("\n========== AUDIT COMPLETE ==========")


if __name__ == "__main__":
    main()
