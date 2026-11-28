
import pandas as pd

from demand_forecasting.utils.paths import DATA_RAW, REPORTS


def main():
    df = pd.read_csv(DATA_RAW / "train.csv")

    repeated = df[
        df.duplicated("Record_ID", keep=False)
    ].copy()

    repeated["Load_Timestamp"] = pd.to_datetime(
        repeated["Load_Timestamp"], errors="coerce"
    )

    # Compare business fields, excluding Record_ID and Load_Timestamp.
    business_columns = [
        c for c in df.columns
        if c not in ["Record_ID", "Load_Timestamp"]
    ]

    grouped = repeated.groupby("Record_ID")

    # Count how many groups differ in each business field.
    differences = grouped[business_columns].nunique(
        dropna=False
    )

    print("\n========== FIELD-LEVEL DIFFERENCES ==========")
    print(
        differences.gt(1).sum()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\n========== RECORD VERSIONING ==========")

    records = []

    for record_id, group in grouped:
        group = group.sort_values("Load_Timestamp")

        if len(group) != 2:
            continue

        old = group.iloc[0]
        new = group.iloc[1]

        changed = [
            col for col in business_columns
            if not (
                (pd.isna(old[col]) and pd.isna(new[col]))
                or old[col] == new[col]
            )
        ]

        records.append({
            "Record_ID": record_id,
            "old_timestamp": old["Load_Timestamp"],
            "new_timestamp": new["Load_Timestamp"],
            "timestamp_order_valid": (
                pd.notna(old["Load_Timestamp"])
                and pd.notna(new["Load_Timestamp"])
                and new["Load_Timestamp"] > old["Load_Timestamp"]
            ),
            "changed_columns": ", ".join(changed),
            "old_units": old.get("Units_Sold"),
            "new_units": new.get("Units_Sold"),
            "old_revenue": old.get("Revenue_USD"),
            "new_revenue": new.get("Revenue_USD"),
            "old_price": old.get("Unit_Price_USD"),
            "new_price": new.get("Unit_Price_USD"),
        })

    audit = pd.DataFrame(records)

    print("Repeated groups with exactly two rows:", len(audit))
    print(
        "Groups with valid timestamp ordering:",
        audit["timestamp_order_valid"].sum()
    )

    print(
        "Groups with changed business fields:",
        (audit["changed_columns"] != "").sum()
    )

    print("\nChanged-field combinations:")
    print(
        audit["changed_columns"].value_counts().head(15).to_string()
    )

    print("\nQuantity changes:")
    print(
        "Increased:",
        (audit["new_units"] > audit["old_units"]).sum()
    )
    print(
        "Decreased:",
        (audit["new_units"] < audit["old_units"]).sum()
    )
    print(
        "Unchanged:",
        (audit["new_units"] == audit["old_units"]).sum()
    )

    print("\nFirst 15 changed records:")
    print(
        audit[audit["changed_columns"] != ""]
        .head(15)
        .to_string(index=False)
    )

    audit.to_csv(
        REPORTS / "record_versioning_audit.csv",
        index=False
    )

    print("\nReport saved:", REPORTS / "record_versioning_audit.csv")


if __name__ == "__main__":
    main()
