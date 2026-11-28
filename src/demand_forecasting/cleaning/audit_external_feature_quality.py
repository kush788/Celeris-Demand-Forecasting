
import re
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def parse_event_date(value, is_end=False):
    """Parse exact dates and YYYY-MM month-only dates separately."""
    if pd.isna(value):
        return pd.NaT

    value = str(value).strip()

    if re.fullmatch(r"\d{4}-\d{2}", value):
        period = pd.Period(value, freq="M")
        return period.end_time if is_end else period.start_time

    return pd.to_datetime(value, errors="coerce")


def audit_macro():
    path = DATA_RAW / "macro_indicators.csv"
    df = pd.read_csv(path)

    print("\n========== MACRO MISSING VALUE AUDIT ==========")

    missing_rows = df[df.isna().any(axis=1)]

    if missing_rows.empty:
        print("No missing values.")
    else:
        print(missing_rows.to_string(index=False))

    print("\nDate duplicates:", df["Date"].duplicated().sum())
    print("Unique months:", df["Date"].nunique())

    print("\nMacro date range:")
    print(df["Date"].min(), "to", df["Date"].max())

    print("\nMissing values by column:")
    print(df.isna().sum().to_string())


def audit_events():
    path = DATA_RAW / "events_calendar.csv"
    df = pd.read_csv(path)

    print("\n========== EVENT DATE AUDIT ==========")

    print("\nOriginal date values:")
    print("Start_Date formats:")
    print(
        df["Start_Date"]
        .dropna()
        .map(lambda x: "MONTH_ONLY" if re.fullmatch(
            r"\d{4}-\d{2}", str(x).strip()
        ) else "EXACT_DATE")
        .value_counts()
        .to_string()
    )

    print("\nEnd_Date formats:")
    print(
        df["End_Date"]
        .dropna()
        .map(lambda x: "MONTH_ONLY" if re.fullmatch(
            r"\d{4}-\d{2}", str(x).strip()
        ) else "EXACT_DATE")
        .value_counts()
        .to_string()
    )

    df["Start_Date_Parsed"] = df["Start_Date"].apply(
        lambda x: parse_event_date(x, is_end=False)
    )

    df["End_Date_Parsed"] = df["End_Date"].apply(
        lambda x: parse_event_date(x, is_end=True)
    )

    invalid_start = df[
        df["Start_Date_Parsed"].isna()
    ]

    invalid_end = df[
        df["End_Date_Parsed"].isna()
    ]

    print("\nUnparseable start dates:")
    if invalid_start.empty:
        print("None")
    else:
        print(
            invalid_start[
                ["Event_ID", "Start_Date", "End_Date", "Event_Type"]
            ].to_string(index=False)
        )

    print("\nMissing or unparseable end dates:")
    if invalid_end.empty:
        print("None")
    else:
        print(
            invalid_end[
                ["Event_ID", "Start_Date", "End_Date", "Event_Type",
                 "Description"]
            ].to_string(index=False)
        )

    reversed_dates = df[
        df["Start_Date_Parsed"].notna()
        & df["End_Date_Parsed"].notna()
        & (
            df["End_Date_Parsed"]
            < df["Start_Date_Parsed"]
        )
    ]

    print("\nEvents where end date is before start date:")
    if reversed_dates.empty:
        print("None")
    else:
        print(
            reversed_dates[
                ["Event_ID", "Start_Date", "End_Date"]
            ].to_string(index=False)
        )

    print("\nEvent scope distribution:")
    print(df["Scope_Type"].value_counts().to_string())

    print("\nEvent type distribution:")
    print(df["Event_Type"].value_counts().to_string())

    print("\nComplete event records:")
    print(
        df[
            [
                "Event_ID",
                "Start_Date",
                "End_Date",
                "Scope_Type",
                "Scope_Value",
                "Event_Type",
                "Description",
            ]
        ].to_string(index=False)
    )


def main():
    audit_macro()
    audit_events()


if __name__ == "__main__":
    main()
