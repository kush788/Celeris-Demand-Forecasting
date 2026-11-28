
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

    business_columns = [
        c for c in df.columns
        if c not in ["Record_ID", "Load_Timestamp"]
    ]

    results = []

    for record_id, group in repeated.groupby("Record_ID"):
        timestamps = group["Load_Timestamp"]

        old = group.sort_values(
            "Load_Timestamp", na_position="first"
        ).iloc[0]

        new = group.sort_values(
            "Load_Timestamp", na_position="first"
        ).iloc[-1]

        changed = [
            col for col in business_columns
            if not (
                (pd.isna(old[col]) and pd.isna(new[col]))
                or old[col] == new[col]
            )
        ]

        if timestamps.isna().any():
            status = "MISSING_TIMESTAMP"
        elif timestamps.nunique() == 1:
            status = "IDENTICAL_TIMESTAMP"
        elif timestamps.is_monotonic_increasing:
            status = "VALID_INCREASING"
        else:
            status = "INVALID_ORDER"

        results.append({
            "Record_ID": record_id,
            "timestamp_status": status,
            "timestamp_count": timestamps.nunique(),
            "changed_business_fields": ", ".join(changed),
            "business_changed": bool(changed),
            "earliest_timestamp": timestamps.min(),
            "latest_timestamp": timestamps.max(),
        })

    audit = pd.DataFrame(results)

    print("\n========== TIMESTAMP RELIABILITY ==========")
    print("\nTimestamp status:")
    print(audit["timestamp_status"].value_counts().to_string())

    print("\nTimestamp status by business changes:")
    print(
        pd.crosstab(
            audit["timestamp_status"],
            audit["business_changed"]
        ).to_string()
    )

    print("\nBusiness changes by timestamp status:")
    print(
        audit.groupby("timestamp_status")[
            "business_changed"
        ].sum().to_string()
    )

    print("\nTimestamp groups with missing or ambiguous ordering:")
    print(
        audit[audit["timestamp_status"] != "VALID_INCREASING"]
        .head(15)
        .to_string(index=False)
    )

    audit.to_csv(
        REPORTS / "timestamp_reliability_audit.csv",
        index=False
    )

    print("\nSaved:", REPORTS / "timestamp_reliability_audit.csv")


if __name__ == "__main__":
    main()
