import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW

macro = pd.read_csv(DATA_RAW / "macro_indicators.csv")

print("\n========== DUPLICATE MACRO MONTHS ==========")

duplicates = macro[
    macro.duplicated(subset=["Date"], keep=False)
].sort_values("Date")

print("Duplicate rows:", len(duplicates))

if len(duplicates):
    print(duplicates.to_string(index=False))

    print("\n========== VALUE DIFFERENCES ==========")

    numeric_columns = macro.select_dtypes(include="number").columns

    for date, group in duplicates.groupby("Date"):
        print(f"\nMonth: {date}")
        for column in numeric_columns:
            values = group[column].dropna().unique()
            if len(values) > 1:
                print(f"CONFLICT: {column} = {values}")
            elif len(values) == 1:
                print(f"{column}: {values[0]}")

