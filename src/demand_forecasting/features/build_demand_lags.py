
import json

import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS


KEYS = ["SKU_ID", "Region"]
LAGS = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]


def build_calendar_lags(train, test):
    """
    Build lag and rolling features on a complete monthly calendar.

    Missing historical months remain NaN. They are never converted
    into zero sales.
    """

    train = train.copy()
    test = test.copy()

    train["Date"] = pd.to_datetime(train["Date"])
    test["Date"] = pd.to_datetime(test["Date"])

    start_date = train["Date"].min()
    end_date = test["Date"].max()

    full_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="MS",
    )

    # Combine observed historical targets and future forecast keys.
    history = train[KEYS + ["Date", "Units_Sold"]].copy()

    future = test[KEYS + ["Date"]].copy()
    future["Units_Sold"] = np.nan

    combined = pd.concat(
        [history, future],
        ignore_index=True,
    )

    if combined.duplicated(KEYS + ["Date"]).any():
        raise ValueError(
            "Duplicate SKU-region-month keys in combined data."
        )

    feature_frames = []

    # Each SKU-region combination gets its own complete calendar.
    for (sku, region), group in combined.groupby(
        KEYS,
        sort=False,
    ):
        series = (
            group.set_index("Date")["Units_Sold"]
            .reindex(full_dates)
            .astype(float)
        )

        features = pd.DataFrame(index=full_dates)

        # Exact calendar-month lags.
        for lag in LAGS:
            features[f"demand_lag_{lag}"] = series.shift(lag)

        # Rolling statistics use only previous months.
        previous = series.shift(1)

        for window in ROLLING_WINDOWS:
            rolling = previous.rolling(
                window=window,
                min_periods=1,
            )

            features[f"demand_rolling_mean_{window}"] = (
                rolling.mean()
            )

            features[f"demand_rolling_std_{window}"] = (
                rolling.std()
            )

            features[f"demand_rolling_count_{window}"] = (
                rolling.count()
            )

        features["demand_history_count"] = (
            previous.expanding().count()
        )

        features["demand_history_mean"] = (
            previous.expanding().mean()
        )

                # Past-only demand intermittency classification.
        # Missing months remain unknown; they are not treated as zero demand.
        observed_months = previous.expanding().count()

        positive_demand = previous.where(previous > 0)

        positive_months = positive_demand.expanding().count()

        positive_mean = positive_demand.expanding().mean()
        positive_std = positive_demand.expanding().std()

        adi = (
            observed_months
            / positive_months.replace(0, np.nan)
        )

        cv2 = (
            positive_std / positive_mean.replace(0, np.nan)
        ) ** 2

        enough_history = (
            (observed_months >= 6)
            & (positive_months >= 2)
            & adi.notna()
            & cv2.notna()
        )

        features["ADI"] = adi
        features["CV2"] = cv2

        features["Intermittency_Class"] = np.select(
            [
                enough_history & (adi < 1.32) & (cv2 < 0.49),
                enough_history & (adi < 1.32) & (cv2 >= 0.49),
                enough_history & (adi >= 1.32) & (cv2 < 0.49),
                enough_history & (adi >= 1.32) & (cv2 >= 0.49),
            ],
            [
                "SMOOTH",
                "ERRATIC",
                "INTERMITTENT",
                "LUMPY",
            ],
            default="INSUFFICIENT_HISTORY",
        )

        features["demand_lag_1_missing"] = (
            features["demand_lag_1"].isna().astype("int8")
        )

        features["demand_lag_12_missing"] = (
            features["demand_lag_12"].isna().astype("int8")
        )

        features["month_sin"] = np.sin(
            2 * np.pi * full_dates.month / 12
        )

        features["month_cos"] = np.cos(
            2 * np.pi * full_dates.month / 12
        )

        features["year_index"] = (
            full_dates.year - start_date.year
        )

        features["SKU_ID"] = sku
        features["Region"] = region
        features["Date"] = full_dates

        feature_frames.append(features.reset_index(drop=True))

    all_features = pd.concat(
        feature_frames,
        ignore_index=True,
    )

    # Attach features only to the original modeling rows.
    train_result = train.merge(
        all_features,
        on=KEYS + ["Date"],
        how="left",
        validate="one_to_one",
    )

    test_result = test.merge(
        all_features,
        on=KEYS + ["Date"],
        how="left",
        validate="one_to_one",
    )

    return train_result, test_result


def main():
    print("\n========== BUILDING DEMAND LAG FEATURES ==========")

    train = pd.read_parquet(
        DATA_PROCESSED / "train_modeling_base.parquet"
    )

    test = pd.read_parquet(
        DATA_PROCESSED / "test_modeling_base.parquet"
    )

    train_features, test_features = build_calendar_lags(
        train,
        test,
    )

    feature_columns = [
        column
        for column in train_features.columns
        if column.startswith("demand_")
        or column in ["month_sin", "month_cos", "year_index"]
    ]

    # Validate output grain and feature compatibility.
    for name, df in [
        ("Training", train_features),
        ("Test", test_features),
    ]:
        duplicates = df.duplicated(
            ["Date", "SKU_ID", "Region"]
        ).sum()

        print(f"\n{name}:")
        print("Rows:", len(df))
        print("Duplicate keys:", duplicates)
        print(
            "Features:",
            len([
                c for c in df.columns
                if c.startswith("demand_")
                or c in ["month_sin", "month_cos", "year_index"]
            ])
        )

        assert duplicates == 0

    assert (
        set(train_features.columns) - {"Units_Sold"}
        == set(test_features.columns)
    )

    # Report missing lag values.
    print("\n--- TRAINING LAG MISSING VALUES ---")

    for column in feature_columns:
        print(
            column,
            ":",
            int(train_features[column].isna().sum()),
        )

    print("\n--- TEST LAG MISSING VALUES ---")

    for column in feature_columns:
        print(
            column,
            ":",
            int(test_features[column].isna().sum()),
        )

    # Save results.
    train_path = (
        DATA_PROCESSED / "train_demand_features.parquet"
    )

    test_path = (
        DATA_PROCESSED / "test_demand_features.parquet"
    )

    train_features.to_parquet(train_path, index=False)
    test_features.to_parquet(test_path, index=False)

    report = {
        "training_rows": len(train_features),
        "test_rows": len(test_features),
        "demand_feature_count": len(feature_columns),
        "training_duplicate_keys": int(
            train_features.duplicated(
                ["Date", "SKU_ID", "Region"]
            ).sum()
        ),
        "test_duplicate_keys": int(
            test_features.duplicated(
                ["Date", "SKU_ID", "Region"]
            ).sum()
        ),
        "training_lag_missing": {
            c: int(train_features[c].isna().sum())
            for c in feature_columns
        },
        "test_lag_missing": {
            c: int(test_features[c].isna().sum())
            for c in feature_columns
        },
    }

    with open(
        REPORTS / "demand_lag_report.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=4)

    print("\n========== DEMAND LAG SUMMARY ==========")
    print(json.dumps(report, indent=4))

    print("\nSaved:")
    print(train_path)
    print(test_path)


if __name__ == "__main__":
    main()
