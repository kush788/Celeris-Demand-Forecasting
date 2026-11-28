
from asyncio import events
import json
import re

import pandas as pd
from yaml import events

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS,
)


KEYS = ["Date", "SKU_ID", "Region"]


def normalize_event_name(value):
    """Convert event type into a safe feature suffix."""
    value = str(value).lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def prepare_events(events):
    """Prepare event table and split customer event scope."""
    events = events.copy()

    events["Date"] = pd.to_datetime(
        events["Month"]
    ).dt.to_period("M").dt.to_timestamp()

    events = events.drop(columns=["Month"])

    events["Scope_Type"] = (
        events["Scope_Type"].astype(str).str.strip()
    )

    events["Scope_Value"] = (
        events["Scope_Value"].astype(str).str.strip()
    )

    # Customer events use: Customer Name | Region
    customer_events = events[
        events["Scope_Type"] == "Customer"
    ].copy()

    if not customer_events.empty:
        parts = customer_events["Scope_Value"].str.split(
            "|", n=1, expand=True
        )

        if parts.shape[1] != 2:
            raise ValueError(
                "Unexpected customer event Scope_Value format."
            )

        customer_events["Event_Customer"] = (
            parts[0].str.strip()
        )
        customer_events["Event_Region"] = (
            parts[1].str.strip()
        )

        if (
            customer_events["Event_Customer"].eq("").any()
            or customer_events["Event_Region"].eq("").any()
        ):
            raise ValueError(
                "Empty customer or region in customer event scope."
            )

    return events, customer_events


def build_event_features(base, events, customer_events):
    """
    Match events to rows according to their scope.

    Events are aggregated to one row per original row.
    This prevents event joins from multiplying sales records.
    """
    base = base.copy()
    base["_row_id"] = range(len(base))

    matches = []

    def add_matches(event_frame, join_columns, scope_name):
        if event_frame.empty:
            return

        right = event_frame[
            join_columns + ["Event_ID", "Event_Type"]
        ].drop_duplicates()

        matched = base[
            ["_row_id"] + join_columns
        ].merge(
            right,
            on=join_columns,
            how="inner",
            validate="many_to_many",
        )

        if not matched.empty:
            matched["Matched_Scope"] = scope_name
            matches.append(
                matched[
                    ["_row_id", "Event_ID", "Event_Type"]
                ]
            )

    # Global events: every row in the matching month.
    global_events = events[
        events["Scope_Type"] == "Global"
    ].copy()

    if not global_events.empty:
        add_matches(
            global_events,
            ["Date"],
            "Global",
        )

    # Region events.
    region_events = events[
        events["Scope_Type"] == "Region"
    ].copy()

    if not region_events.empty:
        region_events = region_events.rename(
            columns={"Scope_Value": "Region"}
        )

        add_matches(
            region_events,
            ["Date", "Region"],
            "Region",
        )

    # Customer + region events.
    if not customer_events.empty:
        customer_right = customer_events.rename(
            columns={
                "Event_Customer": "Customer_Name",
                "Event_Region": "Region",
            }
        )

        add_matches(
            customer_right,
            ["Date", "Customer_Name", "Region"],
            "Customer",
        )

    # Product family events.
    product_events = events[
        events["Scope_Type"] == "Product_Family"
    ].copy()

    if not product_events.empty:
        product_events = product_events.rename(
            columns={"Scope_Value": "Product_Family"}
        )

        add_matches(
            product_events,
            ["Date", "Product_Family"],
            "Product_Family",
        )

    # Sales channel events.
    channel_events = events[
        events["Scope_Type"] == "Channel"
    ].copy()

    if not channel_events.empty:
        channel_events = channel_events.rename(
            columns={"Scope_Value": "Sales_Channel"}
        )

        add_matches(
            channel_events,
            ["Date", "Sales_Channel"],
            "Channel",
        )

    # Aggregate event matches by original row and event type.
    if matches:
        all_matches = pd.concat(
            matches,
            ignore_index=True,
        ).drop_duplicates(
            ["_row_id", "Event_ID"]
        )

        all_matches["Event_Feature"] = (
            all_matches["Event_Type"].map(normalize_event_name)
        )

        event_counts = (
            all_matches.groupby(
                ["_row_id", "Event_Feature"]
            )
            .size()
            .unstack(fill_value=0)
        )

        event_counts.columns = [
            f"event_{column}_count"
            for column in event_counts.columns
        ]

        event_counts = event_counts.reset_index()

        base = base.merge(
            event_counts,
            on="_row_id",
            how="left",
            validate="one_to_one",
        )

    base = base.drop(columns=["_row_id"])

    event_columns = [
        column
        for column in base.columns
        if column.startswith("event_")
    ]

    for column in event_columns:
        base[column] = base[column].fillna(0).astype("int16")

    return base


def build_base_dataset(
    source,
    sku_master,
    macro,
    events,
    customer_events,
    is_training,
):
    """Build a feature-compatible train or test dataset."""
    df = source.copy()

    df["Date"] = pd.to_datetime(
        df["Date"]
    ).dt.to_period("M").dt.to_timestamp()

    # Add SKU lifecycle and product attributes.
    sku_columns = [
        "SKU_ID",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
        "EOL_Date",
        "Replaces_SKU",
        "Lifecycle_Status",
    ]

    df = df.merge(
        sku_master[sku_columns],
        on="SKU_ID",
        how="left",
        validate="many_to_one",
        indicator="_sku_merge",
    )

    unmatched_skus = int(
        (df["_sku_merge"] != "both").sum()
    )

    if unmatched_skus:
        raise ValueError(
            f"{unmatched_skus} rows did not match SKU master."
        )

    df = df.drop(columns="_sku_merge")

    df["Launch_Date"] = pd.to_datetime(
        df["Launch_Date"], errors="coerce"
    )

    df["EOL_Date"] = pd.to_datetime(
        df["EOL_Date"], errors="coerce"
    )

    # Merge macro indicators by month.
    macro = macro.copy()
    macro["Date"] = pd.to_datetime(
        macro["Date"]
    ).dt.to_period("M").dt.to_timestamp()

    macro_features = [
        column
        for column in macro.columns
        if column not in [
            "Date",
            "Year",
            "Month",
            "Macro_Original_Row_Count",
        ]
    ]

    df = df.merge(
        macro[["Date"] + macro_features],
        on="Date",
        how="left",
        validate="many_to_one",
        indicator="_macro_merge",
    )

    missing_macro_rows = int(
        (df["_macro_merge"] != "both").sum()
    )

    if missing_macro_rows:
        raise ValueError(
            f"{missing_macro_rows} rows have no macro month."
        )

    df = df.drop(columns="_macro_merge")

    # Add correctly scoped event counts.
    df = build_event_features(
        df,
        events,
        customer_events,
    )

    # Keep only model-relevant columns.
    base_columns = [
        "Date",
        "Year",
        "Month",
        "SKU_ID",
        "Region",
        "Product_Family",
        "Business_Unit",
        "SKU_Description",
        "Customer_Name",
        "Sales_Channel",
        "Size_Class",
        "Powertrain_Application",
        "Launch_Date",
        "EOL_Date",
        "Replaces_SKU",
        "Lifecycle_Status",
    ]

    event_columns = sorted(
        column for column in df.columns
        if column.startswith("event_")
    )

    final_columns = (
        base_columns + macro_features + event_columns
    )

    if is_training:
        final_columns.append("Units_Sold")

    df = df[final_columns].copy()

    # Validate the modeling grain.
    duplicate_count = int(
        df.duplicated(KEYS).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate SKU-region-month rows."
        )

    return df


def main():
    print("\n========== BUILDING MODELING BASE ==========")

    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    test = pd.read_csv(
        DATA_RAW / "test.csv"
    )

    sku_master = pd.read_csv(
        DATA_RAW / "sku_master.csv"
    )

    macro = pd.read_parquet(
        DATA_PROCESSED / "macro_monthly.parquet"
    )

    events = pd.read_parquet(
        DATA_PROCESSED / "events_monthly.parquet"
    )

    events, customer_events = prepare_events(events)

    train_base = build_base_dataset(
        train,
        sku_master,
        macro,
        events,
        customer_events,
        is_training=True,
    )

    test_base = build_base_dataset(
        test,
        sku_master,
        macro,
        events,
        customer_events,
        is_training=False,
    )

    # Align event feature columns between training and test.
    train_event_columns = {
        column for column in train_base.columns
        if column.startswith("event_")
    }

    test_event_columns = {
        column for column in test_base.columns
        if column.startswith("event_")
    }

    all_event_columns = sorted(
        train_event_columns | test_event_columns
    )

    for column in all_event_columns:
        if column not in train_base.columns:
            train_base[column] = 0

        if column not in test_base.columns:
            test_base[column] = 0

        train_base[column] = train_base[column].fillna(0).astype("int16")
        test_base[column] = test_base[column].fillna(0).astype("int16")

    # Verify train/test feature compatibility.
    train_features = set(train_base.columns) - {"Units_Sold"}
    test_features = set(test_base.columns)

    if train_features != test_features:
        raise ValueError(
            "Training and test feature columns do not match.\n"
            f"Train only: {sorted(train_features - test_features)}\n"
            f"Test only: {sorted(test_features - train_features)}"
        )

    # Save datasets.
    train_path = (
        DATA_PROCESSED / "train_modeling_base.parquet"
    )

    test_path = (
        DATA_PROCESSED / "test_modeling_base.parquet"
    )

    train_base.to_parquet(train_path, index=False)
    test_base.to_parquet(test_path, index=False)

    report = {
        "training_rows": len(train_base),
        "test_rows": len(test_base),
        "training_unique_keys": int(
            train_base[KEYS].drop_duplicates().shape[0]
        ),
        "test_unique_keys": int(
            test_base[KEYS].drop_duplicates().shape[0]
        ),
        "training_duplicate_keys": int(
            train_base.duplicated(KEYS).sum()
        ),
        "test_duplicate_keys": int(
            test_base.duplicated(KEYS).sum()
        ),
        "training_features": len(train_features),
        "test_features": len(test_features),
        "event_features": sorted(
            column for column in train_base.columns
            if column.startswith("event_")
        ),
        "training_missing_targets": int(
            train_base["Units_Sold"].isna().sum()
        ),
        "training_missing_macro_values": {
            column: int(train_base[column].isna().sum())
            for column in macro.columns
            if column in train_base.columns
            and column not in ["Date", "Year", "Month"]
        },

        "test_missing_macro_values": {
            column: int(test_base[column].isna().sum())
            for column in macro.columns
            if column in test_base.columns
            and column not in ["Date", "Year", "Month"]
        },
        "training_date_range": [
            str(train_base["Date"].min().date()),
            str(train_base["Date"].max().date()),
        ],
        "test_date_range": [
            str(test_base["Date"].min().date()),
            str(test_base["Date"].max().date()),
        ],
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    with open(
        REPORTS / "modeling_base_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== MODELING BASE SUMMARY ==========")
    print(json.dumps(report, indent=4))

    print("\nSaved:")
    print(train_path)
    print(test_path)
    print(REPORTS / "modeling_base_report.json")


if __name__ == "__main__":
    main()
