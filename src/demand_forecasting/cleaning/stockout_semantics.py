
import json
import numpy as np
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    REPORTS
)


def main():

    stock = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    clean = pd.read_parquet(
        DATA_PROCESSED / "train_cleaned.parquet"
    )

    # Convert numeric columns
    cols = [
        "Requested_Units",
        "Carried_In_Units",
        "Shipped_Units",
        "Backordered_Units",
        "Lost_Units",
        "Fill_Rate_Pct"
    ]

    for col in cols:
        stock[col] = pd.to_numeric(
            stock[col], errors="coerce"
        )

    print("\n========== FILL RATE INVESTIGATION ==========")

    # Candidate 1: Shipped / Requested
    denominator_1 = stock["Requested_Units"]

    candidate_1 = np.where(
        denominator_1 > 0,
        stock["Shipped_Units"] / denominator_1 * 100,
        np.nan
    )

    # Candidate 2: Shipped / (Requested + Carried)
    denominator_2 = (
        stock["Requested_Units"]
        + stock["Carried_In_Units"]
    )

    candidate_2 = np.where(
        denominator_2 > 0,
        stock["Shipped_Units"] / denominator_2 * 100,
        np.nan
    )

    recorded = stock["Fill_Rate_Pct"]

    candidates = {
        "shipped/requested (%)": candidate_1,
        "shipped/(requested+carried) (%)": candidate_2,
        "shipped/requested (fraction)": candidate_1 / 100,
        "shipped/(requested+carried) (fraction)": candidate_2 / 100
    }

    results = {}

    for name, calculated in candidates.items():

        difference = np.abs(
            recorded.to_numpy(dtype=float) - calculated
        )

        valid = np.isfinite(difference)

        results[name] = {
            "valid_comparisons": int(valid.sum()),
            "within_0.01": int(
                (difference[valid] <= 0.01).sum()
            ),
            "within_1_percentage_point": int(
                (difference[valid] <= 1).sum()
            ),
            "mean_absolute_difference": (
                float(difference[valid].mean())
                if valid.any() else None
            )
        }

    for name, result in results.items():
        print(f"\n{name}")
        print(json.dumps(result, indent=2))

    # Show the actual recorded and candidate values
    stock["Calculated_Fill_Rate"] = candidate_2

    stock["Fill_Rate_Difference"] = (
        stock["Fill_Rate_Pct"]
        - stock["Calculated_Fill_Rate"]
    )

    print("\nRecorded fill-rate distribution:")
    print(stock["Fill_Rate_Pct"].describe())

    print("\nCalculated fill-rate distribution:")
    print(stock["Calculated_Fill_Rate"].describe())

    print("\nSample discrepancies:")
    print(
        stock.loc[
            stock["Fill_Rate_Difference"].abs() > 1,
            [
                "Date",
                "SKU_ID",
                "Region",
                "Requested_Units",
                "Carried_In_Units",
                "Shipped_Units",
                "Fill_Rate_Pct",
                "Calculated_Fill_Rate"
            ]
        ].head(20).to_string(index=False)
    )

    # Investigate unmatched stockout keys
    print("\n========== UNMATCHED KEY INVESTIGATION ==========")

    keys = ["Date", "SKU_ID", "Region"]

    clean_keys = clean[keys].drop_duplicates()

    unmatched = stock.merge(
        clean_keys,
        on=keys,
        how="left",
        indicator=True
    )

    unmatched = unmatched[
        unmatched["_merge"] == "left_only"
    ].copy()

    clean_skus = set(clean["SKU_ID"].dropna())
    clean_regions = set(clean["Region"].dropna())
    clean_dates = set(clean["Date"].dropna())

    unmatched["SKU_Exists"] = unmatched["SKU_ID"].isin(
        clean_skus
    )

    unmatched["Region_Exists"] = unmatched["Region"].isin(
        clean_regions
    )

    unmatched["Date_Exists"] = unmatched["Date"].isin(
        clean_dates
    )

    print("Unmatched keys:", len(unmatched))
    print(
        "SKU exists in clean data:",
        int(unmatched["SKU_Exists"].sum())
    )
    print(
        "Region exists in clean data:",
        int(unmatched["Region_Exists"].sum())
    )
    print(
        "Date exists in clean data:",
        int(unmatched["Date_Exists"].sum())
    )

    # Save results
    REPORTS.mkdir(parents=True, exist_ok=True)

    unmatched.to_csv(
        REPORTS / "unmatched_stockout_diagnostics.csv",
        index=False
    )

    with open(
        REPORTS / "stockout_semantics_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    print("\nDiagnostics saved successfully.")


if __name__ == "__main__":
    main()
