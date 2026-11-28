
import pandas as pd

from demand_forecasting.utils.paths import DATA_PROCESSED, REPORTS


def main():
    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    keys = ["SKU_ID", "Region", "Month"]

    train["Month"] = pd.to_datetime(
        train["Date"]
    ).dt.to_period("M")

    # Aggregate observed sales by SKU, region and month
    sales = (
        train.groupby(keys)
        .agg(
            Units_Sold=("Units_Sold", "sum"),
            Sales_Records=("Record_ID", "count"),
        )
        .reset_index()
    )

    # Build the expected monthly calendar
    coverage = (
        sales.groupby(["SKU_ID", "Region"])["Month"]
        .agg(first_month="min", last_month="max")
        .reset_index()
    )

    parts = []

    for row in coverage.itertuples(index=False):
        months = pd.period_range(
            row.first_month,
            row.last_month,
            freq="M",
        )

        parts.append(pd.DataFrame({
            "SKU_ID": row.SKU_ID,
            "Region": row.Region,
            "Month": months,
        }))

    panel = pd.concat(parts, ignore_index=True)

    panel = panel.merge(
        sales,
        on=keys,
        how="left",
    )

    panel["Sales_Observed"] = panel["Units_Sold"].notna()

    panel = panel.sort_values(keys).reset_index(drop=True)

    grouped = panel.groupby(["SKU_ID", "Region"])

    # Examine neighboring months without filling missing targets
    panel["Previous_Month_Observed"] = grouped[
        "Sales_Observed"
    ].shift(1).fillna(False)

    panel["Next_Month_Observed"] = grouped[
        "Sales_Observed"
    ].shift(-1).fillna(False)

    panel["Previous_Month_Units"] = grouped[
        "Units_Sold"
    ].shift(1)

    panel["Next_Month_Units"] = grouped[
        "Units_Sold"
    ].shift(-1)

    panel["Previous_Month"] = grouped["Month"].shift(1)
    panel["Next_Month"] = grouped["Month"].shift(-1)

    missing = panel.loc[
        ~panel["Sales_Observed"]
    ].copy()

    def gap_type(row):
        if (
            row["Previous_Month_Observed"]
            and row["Next_Month_Observed"]
        ):
            return "ISOLATED_GAP"

        if (
            not row["Previous_Month_Observed"]
            and not row["Next_Month_Observed"]
        ):
            return "GAP_BETWEEN_GAPS"

        return "GAP_AT_EDGE_OF_SEQUENCE"

    missing["Gap_Type"] = missing.apply(
        gap_type,
        axis=1,
    )

    # Summarize missing-month patterns
    print("\n========== MISSING MONTH CONTEXT ==========")
    print("Total missing months:", len(missing))

    print("\nGap type distribution:")
    print(missing["Gap_Type"].value_counts().to_string())

    print("\nPrevious and next sales availability:")
    print(
        pd.crosstab(
            missing["Previous_Month_Observed"],
            missing["Next_Month_Observed"],
            rownames=["Previous observed"],
            colnames=["Next observed"],
        ).to_string()
    )

    print("\nNeighboring sales statistics:")
    print(
        missing[
            ["Previous_Month_Units", "Next_Month_Units"]
        ].describe().round(2).to_string()
    )

    print("\nMissing months by region and gap type:")
    print(
        missing.groupby(
            ["Region", "Gap_Type"]
        ).size().unstack(fill_value=0).to_string()
    )

    print("\nSample isolated gaps:")
    print(
        missing.loc[
            missing["Gap_Type"] == "ISOLATED_GAP",
            [
                "SKU_ID",
                "Region",
                "Month",
                "Previous_Month_Units",
                "Next_Month_Units",
            ],
        ].head(20).to_string(index=False)
    )

    # Save detailed report
    REPORTS.mkdir(parents=True, exist_ok=True)

    missing["Month"] = missing["Month"].astype(str)

    output_path = REPORTS / "missing_month_context.csv"

    missing.to_csv(output_path, index=False)

    print("\nSaved report:")
    print(output_path)


if __name__ == "__main__":
    main()
