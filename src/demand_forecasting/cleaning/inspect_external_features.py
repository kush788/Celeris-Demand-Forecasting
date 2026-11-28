
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW


def inspect_file(filename):
    path = DATA_RAW / filename
    df = pd.read_csv(path)

    print(f"\n{'=' * 65}")
    print(f"FILE: {filename}")
    print("=" * 65)

    print("\nShape:", df.shape)

    print("\nColumns and data types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "None")

    print("\nSample records:")
    print(df.head(5).to_string(index=False))

    date_columns = [
        col for col in df.columns
        if "date" in col.lower()
        or col.lower() in ["month", "period"]
    ]

    for col in date_columns:
        parsed = pd.to_datetime(df[col], errors="coerce")

        print(f"\nDate analysis: {col}")
        print("Valid dates:", parsed.notna().sum())
        print("Invalid/missing dates:", parsed.isna().sum())

        if parsed.notna().any():
            print("Minimum:", parsed.min())
            print("Maximum:", parsed.max())

    print("\nExact duplicate rows:", df.duplicated().sum())


def main():
    inspect_file("macro_indicators.csv")
    inspect_file("events_calendar.csv")


if __name__ == "__main__":
    main()
