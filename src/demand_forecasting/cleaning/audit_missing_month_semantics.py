
import pandas as pd

from demand_forecasting.utils.paths import (
    DATA_PROCESSED,
    DATA_RAW,
    REPORTS,
)


def main():
    train = pd.read_parquet(
        DATA_PROCESSED / "train_standardized_candidate.parquet"
    )

    stockouts = pd.read_parquet(
        DATA_PROCESSED / "stockouts_normalized.parquet"
    )

    master = pd.read_csv(
        DATA_RAW / "sku_master.csv"
    )

    keys = ["SKU_ID", "Region", "Month"]

    # --------------------------------------------------
    # 1. Prepare monthly sales data
    # --------------------------------------------------

    train["Month"] = pd.to_datetime(
        train["Date"]
    ).dt.to_period("M")

    sales_monthly = (
        train.groupby(keys)
        .agg(
            Units_Sold=("Units_Sold", "sum"),
            Sales_Records=("Record_ID", "count"),
        )
        .reset_index()
    )

    if sales_monthly.duplicated(keys).any():
        raise ValueError("Duplicate monthly sales keys detected.")

    # --------------------------------------------------
    # 2. Prepare monthly stockout data
    # --------------------------------------------------

    stockouts["Month"] = pd.to_datetime(
        stockouts["Date"]
    ).dt.to_period("M")

    stockout_monthly = (
        stockouts.groupby(keys)
        .agg(
            Stockout_Records=("SKU_ID", "size"),
            Requested_Units=("Requested_Units", "sum"),
            Shipped_Units=("Shipped_Units", "sum"),
            Backordered_Units=("Backordered_Units", "sum"),
            Lost_Units=("Lost_Units", "sum"),
            Stockout_Days=("Stockout_Days", "max"),
        )
        .reset_index()
    )

    if stockout_monthly.duplicated(keys).any():
        raise ValueError("Duplicate monthly stockout keys detected.")

    # --------------------------------------------------
    # 3. Build expected monthly calendar for each pair
    # --------------------------------------------------

    coverage = (
        sales_monthly.groupby(["SKU_ID", "Region"])["Month"]
        .agg(first_month="min", last_month="max")
        .reset_index()
    )

    expected_parts = []

    for row in coverage.itertuples(index=False):
        months = pd.period_range(
            start=row.first_month,
            end=row.last_month,
            freq="M",
        )

        expected_parts.append(
            pd.DataFrame({
                "SKU_ID": row.SKU_ID,
                "Region": row.Region,
                "Month": months,
            })
        )

    expected = pd.concat(
        expected_parts,
        ignore_index=True,
    )

    # --------------------------------------------------
    # 4. Join sales and stockout observations
    # --------------------------------------------------

    panel = expected.merge(
        sales_monthly,
        on=keys,
        how="left",
        indicator="sales_merge",
    )

    panel = panel.merge(
        stockout_monthly,
        on=keys,
        how="left",
    )

    panel["Sales_Observed"] = (
        panel["sales_merge"] == "both"
    )

    panel["Stockout_Observed"] = (
        panel["Stockout_Records"].notna()
    )

    panel["Units_Sold"] = panel["Units_Sold"].fillna(0)

    # --------------------------------------------------
    # 5. Add product lifecycle dates
    # --------------------------------------------------

    master["Launch_Date"] = pd.to_datetime(
        master["Launch_Date"],
        errors="coerce",
    )

    master["EOL_Date"] = pd.to_datetime(
        master["EOL_Date"],
        errors="coerce",
    )

    lifecycle = master[
        ["SKU_ID", "Launch_Date", "EOL_Date", "Lifecycle_Status"]
    ].copy()

    panel = panel.merge(
        lifecycle,
        on="SKU_ID",
        how="left",
        validate="many_to_one",
    )

    panel["Month_Start"] = panel["Month"].dt.to_timestamp()

    panel["Before_Launch"] = (
        panel["Launch_Date"].notna()
        & (
            panel["Month_Start"].dt.to_period("M")
            < panel["Launch_Date"].dt.to_period("M")
        )
    )

    panel["After_EOL"] = (
        panel["EOL_Date"].notna()
        & (
            panel["Month_Start"].dt.to_period("M")
            > panel["EOL_Date"].dt.to_period("M")
        )
    )

    # --------------------------------------------------
    # 6. Isolate missing sales months
    # --------------------------------------------------

    missing = panel.loc[
        ~panel["Sales_Observed"]
    ].copy()

    def classify(row):
        if row["Before_Launch"]:
            return "BEFORE_LAUNCH"

        if row["After_EOL"]:
            return "AFTER_EOL"

        if row["Stockout_Observed"]:
            return "MISSING_SALES_WITH_STOCKOUT_RECORD"

        return "MISSING_SALES_WITHOUT_STOCKOUT_RECORD"

    missing["Missing_Month_Type"] = missing.apply(
        classify,
        axis=1,
    )

    # --------------------------------------------------
    # 7. Print diagnostic results
    # --------------------------------------------------

    print("\n========== MISSING MONTH SEMANTICS ==========")

    print("Expected SKU-region-month rows:", len(panel))
    print("Observed sales months:", panel["Sales_Observed"].sum())
    print("Missing sales months:", len(missing))

    print("\nMissing month classification:")
    print(
        missing["Missing_Month_Type"]
        .value_counts()
        .to_string()
    )

    print("\nMissing months with stockout records:",
          missing["Stockout_Observed"].sum())

    print("Missing months without stockout records:",
          (~missing["Stockout_Observed"]).sum())

    print("\nMissing months with nonzero stockout days:")
    print(
        (
            missing["Stockout_Days"].fillna(0) > 0
        ).sum()
    )

    print("\nStockout record coverage in missing months:")
    print(
        missing.groupby("Missing_Month_Type").agg(
            missing_months=("SKU_ID", "size"),
            avg_stockout_days=("Stockout_Days", "mean"),
            avg_requested_units=("Requested_Units", "mean"),
            avg_lost_units=("Lost_Units", "mean"),
            avg_backordered_units=("Backordered_Units", "mean"),
        ).round(2).to_string()
    )

    print("\nMissing months by region:")
    print(
        missing.groupby("Region").agg(
            missing_months=("SKU_ID", "size"),
            with_stockout=("Stockout_Observed", "sum"),
        ).to_string()
    )

    print("\nMost frequently missing SKU-region pairs:")
    print(
        missing.groupby(["SKU_ID", "Region"])
        .size()
        .sort_values(ascending=False)
        .head(20)
        .to_string()
    )

    # --------------------------------------------------
    # 8. Save detailed report
    # --------------------------------------------------

    REPORTS.mkdir(parents=True, exist_ok=True)

    output_path = REPORTS / "missing_month_semantics.csv"

    missing["Month"] = missing["Month"].astype(str)

    missing.to_csv(
        output_path,
        index=False,
    )

    print("\nSaved detailed diagnostic:")
    print(output_path)


if __name__ == "__main__":
    main()
