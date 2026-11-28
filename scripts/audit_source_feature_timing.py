import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW

files = [
    "macro_indicators.csv",
    "events_calendar.csv",
    "sku_master.csv",
]

for filename in files:
    path = DATA_RAW / filename
    df = pd.read_csv(path)

    print("\n" + "=" * 90)
    print("FILE:", filename)
    print("=" * 90)

    print("\nCOLUMNS:")
    for column in df.columns:
        print(" -", column)

    print("\nSAMPLE ROWS:")
    print(df.head(8).to_string(index=False))

    print("\nDATE-RELATED COLUMNS:")
    date_columns = [
        column for column in df.columns
        if any(term in column.lower() for term in [
            "date", "month", "time", "period", "effective",
            "announcement", "publish", "release"
        ])
    ]

    for column in date_columns:
        print(f"\n{column}:")
        print(df[column].head(12).to_string(index=False))

