
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, DATA_PROCESSED, REPORTS


def parse_event_months(series):
    """Parse both YYYY-MM and YYYY-MM-DD into monthly periods."""

    values = series.astype("string").str.strip()

    result = pd.Series(
        pd.NaT,
        index=series.index,
        dtype="period[M]",
    )

    month_only = values.str.fullmatch(r"\d{4}-\d{2}", na=False)

    result.loc[month_only] = pd.PeriodIndex(
        values.loc[month_only],
        freq="M",
    )

    exact_dates = values.notna() & ~month_only

    parsed = pd.to_datetime(
        values.loc[exact_dates],
        format="%Y-%m-%d",
        errors="coerce",
    )

    result.loc[exact_dates] = parsed.dt.to_period("M")

    return result

def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # ==================================================
    # 1. CLEAN MACRO INDICATORS
    # ==================================================
    macro = pd.read_csv(DATA_RAW / "macro_indicators.csv")

    macro["Month_Key"] = pd.to_datetime(
        macro["Date"], errors="coerce"
    ).dt.to_period("M")

    if macro["Month_Key"].isna().any():
        raise ValueError("Macro dataset contains invalid dates.")

    duplicate_report = (
        macro.groupby("Month_Key")
        .size()
        .reset_index(name="Original_Row_Count")
    )

    duplicate_report = duplicate_report[
        duplicate_report["Original_Row_Count"] > 1
    ]

    numeric_columns = [
        column for column in macro.select_dtypes(include="number").columns
        if column not in ["Year", "Month"]
    ]

    macro_monthly = (
        macro.groupby("Month_Key", as_index=False)[numeric_columns]
        .mean()
    )

    macro_monthly["Year"] = macro_monthly["Month_Key"].dt.year
    macro_monthly["Month"] = macro_monthly["Month_Key"].dt.month
    macro_monthly["Macro_Original_Row_Count"] = (
        macro.groupby("Month_Key").size().values
    )

    macro_monthly["Date"] = (
        macro_monthly["Month_Key"].dt.to_timestamp()
    )

    macro_monthly = macro_monthly.drop(columns="Month_Key")

    macro_monthly.to_parquet(
        DATA_PROCESSED / "macro_monthly.parquet",
        index=False,
    )

    duplicate_report["Month_Key"] = (
        duplicate_report["Month_Key"].astype(str)
    )

    duplicate_report.to_csv(
        REPORTS / "macro_duplicate_resolution.csv",
        index=False,
    )

    print("\n========== MACRO PROCESSING ==========")
    print("Original rows:", len(macro))
    print("Monthly rows:", len(macro_monthly))
    print("Duplicate months resolved:", len(duplicate_report))
    print("\nDuplicate resolution:")
    print(duplicate_report.to_string(index=False))
    print("\nMissing values after aggregation:")
    print(macro_monthly.isna().sum().to_string())

    # ==================================================
    # 2. EXPAND EVENTS INTO MONTHLY RECORDS
    # ==================================================
    events = pd.read_csv(DATA_RAW / "events_calendar.csv")

    test = pd.read_csv(DATA_RAW / "test.csv")

    test_months = pd.to_datetime(
        test["Date"], errors="coerce"
    ).dt.to_period("M")

    if test_months.isna().any():
        raise ValueError("Test dataset contains invalid dates.")

    forecast_end = test_months.max()

    events["Start_Period"] = parse_event_months(
        events["Start_Date"]
    )

    events["End_Period"] = parse_event_months(
        events["End_Date"]
    )

    if events["Start_Period"].isna().any():
        raise ValueError("An event has an invalid start date.")

    monthly_events = []

    for event in events.itertuples(index=False):
        start = event.Start_Period

        # EV-052 has no end date because it represents
        # a permanent capacity increase.
        if pd.isna(event.End_Period):
            end = forecast_end
        else:
            end = event.End_Period

        if end < start:
            raise ValueError(
                f"Event {event.Event_ID} ends before it starts."
            )

        # Only expand months relevant to historical training
        # and the test forecast horizon.
        expansion_start = max(start, pd.Period("2019-01", freq="M"))
        expansion_end = min(end, forecast_end)

        if expansion_start > expansion_end:
            continue

        for month in pd.period_range(
            expansion_start,
            expansion_end,
            freq="M",
        ):
            monthly_events.append({
                "Event_ID": event.Event_ID,
                "Month": month.to_timestamp(),
                "Scope_Type": event.Scope_Type,
                "Scope_Value": event.Scope_Value,
                "Event_Type": event.Event_Type,
                "Description": event.Description,
            })

    events_monthly = pd.DataFrame(monthly_events)

    events_monthly.to_parquet(
        DATA_PROCESSED / "events_monthly.parquet",
        index=False,
    )

    print("\n========== EVENT PROCESSING ==========")
    print("Original events:", len(events))
    print("Expanded event-month rows:", len(events_monthly))
    print("Forecast horizon ends:", forecast_end)

    print("\nEvent counts by scope:")
    print(events_monthly["Scope_Type"].value_counts().to_string())

    print("\nEvent-month counts by event type:")
    print(events_monthly["Event_Type"].value_counts().to_string())

    print("\nEV-052 verification:")
    print(
        events_monthly.loc[
            events_monthly["Event_ID"] == "EV-052",
            ["Event_ID", "Month", "Scope_Type", "Scope_Value"],
        ].to_string(index=False)
    )

    print("\n========== OUTPUT FILES ==========")
    print(DATA_PROCESSED / "macro_monthly.parquet")
    print(DATA_PROCESSED / "events_monthly.parquet")
    print(REPORTS / "macro_duplicate_resolution.csv")


if __name__ == "__main__":
    main()
