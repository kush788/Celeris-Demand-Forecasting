
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, REPORTS


def main():
    df = pd.read_csv(DATA_RAW / "train.csv")

    # Identify every row belonging to a repeated Record_ID.
    repeated = df[
        df.duplicated(subset=["Record_ID"], keep=False)
    ].copy()

    repeated = repeated.sort_values(
        ["Record_ID", "Load_Timestamp"]
    )

    # Count distinct values for every column within each Record_ID.
    columns_to_check = [
        col for col in df.columns if col != "Record_ID"
    ]

    grouped = repeated.groupby("Record_ID")

    summary = grouped[columns_to_check].nunique(
        dropna=False
    )

    summary["different_columns"] = (
        summary > 1
    ).sum(axis=1)

    print("\n========== DUPLICATE RECORD_ID AUDIT ==========")
    print("Raw rows:", len(df))
    print("Rows with repeated Record_ID:", len(repeated))
    print("Repeated Record_ID groups:", repeated["Record_ID"].nunique())

    print("\nNumber of different columns per duplicate group:")
    print(summary["different_columns"].value_counts().sort_index())

    print("\nGroups with conflicting values:")
    print((summary["different_columns"] > 0).sum())

    print("\nGroups identical across all other columns:")
    print((summary["different_columns"] == 0).sum())

    print("\nExamples of conflicting groups:")
    conflicting_ids = summary[
        summary["different_columns"] > 0
    ].head(10).index

    for record_id in conflicting_ids:
        print(f"\nRecord_ID: {record_id}")
        print(
            repeated[repeated["Record_ID"] == record_id]
            .to_string(index=False)
        )

    # Save the complete audit.
    repeated.to_csv(
        REPORTS / "duplicate_record_id_details.csv",
        index=False
    )

    summary.reset_index().to_csv(
        REPORTS / "duplicate_record_id_summary.csv",
        index=False
    )

    print("\nReports saved in:", REPORTS)


if __name__ == "__main__":
    main()
