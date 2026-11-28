from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
FORECASTS = DATA / "forecasts"
REPORTS = ROOT / "reports"
FROZEN = REPORTS / "final_evaluation_frozen"

st.set_page_config(
    page_title="Celeris | Demand Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Celeris Demand Intelligence")
st.caption(
    "Demand forecasting, data quality, anomaly monitoring "
    "and model evaluation | Historical: Jan 2019–Oct 2026"
)


# ---------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------


@st.cache_data(show_spinner="Loading historical prices...")
def load_pricing():
    cleaned = pd.read_parquet(
        PROCESSED / "train_cleaned.parquet"
    )
    cleaned["Date"] = pd.to_datetime(
        cleaned["Date"], errors="coerce"
    )

    prices = cleaned[
        cleaned["Unit_Price_USD"].notna()
        & (cleaned["Unit_Price_USD"] > 0)
        & cleaned["Date"].notna()
    ].copy()

    latest_prices = (
        prices.sort_values("Date")
        .groupby(["SKU_ID", "Region"], as_index=False)
        .tail(1)
        [["SKU_ID", "Region", "Unit_Price_USD", "Date"]]
        .rename(columns={"Date": "Price_Date"})
    )

    master = pd.read_csv(DATA / "raw" / "sku_master.csv")
    replacements = master[
        ["SKU_ID", "Replaces_SKU"]
    ].drop_duplicates("SKU_ID")

    return latest_prices, replacements


@st.cache_data(show_spinner="Loading historical demand...")
def load_history():
    df = pd.read_parquet(
        PROCESSED / "train_demand_features.parquet"
    )
    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    cleaned = pd.read_parquet(
        PROCESSED / "train_cleaned.parquet"
    )

    cleaned["Date"] = pd.to_datetime(
        cleaned["Date"], errors="coerce"
    )

    revenue = cleaned[
        ["Date", "SKU_ID", "Region", "Revenue_USD"]
    ].copy()

    df = df.merge(
        revenue,
        on=["Date", "SKU_ID", "Region"],
        how="left",
        validate="one_to_one",
    )

    return df


@st.cache_data(show_spinner="Loading forecast...")
def load_forecast():
    path = FORECASTS / "celeris_final_demand_forecasts.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    metadata_path = PROCESSED / "test_modeling_base.parquet"
    metadata = pd.read_parquet(metadata_path)

    keys = ["Date", "SKU_ID", "Region"]
    metadata["Date"] = pd.to_datetime(
        metadata["Date"], errors="coerce"
    )

    metadata_columns = [
        c for c in [
            "Date", "SKU_ID", "Region", "Product_Family",
            "Business_Unit", "SKU_Description", "Customer_Name",
            "Sales_Channel", "Lifecycle_Status",
        ]
        if c in metadata.columns
    ]

    metadata = metadata[metadata_columns].drop_duplicates(keys)

    df = df.merge(
        metadata,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    # Latest observed price for each SKU-region.
    latest_prices, replacements = load_pricing()

    df = df.merge(
        latest_prices,
        on=["SKU_ID", "Region"],
        how="left",
        validate="many_to_one",
    )

    df = df.merge(
        replacements,
        on="SKU_ID",
        how="left",
        validate="many_to_one",
    )

    # Fallback: use the documented replacement SKU's
    # latest observed price in the same region.
    replacement_prices = latest_prices[
        ["SKU_ID", "Region", "Unit_Price_USD"]
    ].rename(columns={
        "SKU_ID": "Replaces_SKU",
        "Unit_Price_USD": "Replacement_Unit_Price_USD",
    })

    df = df.merge(
        replacement_prices,
        on=["Replaces_SKU", "Region"],
        how="left",
        validate="many_to_one",
    )

    missing_price = df["Unit_Price_USD"].isna()

    df.loc[missing_price, "Unit_Price_USD"] = (
        df.loc[missing_price, "Replacement_Unit_Price_USD"]
    )

    df["Price_Source"] = np.where(
        missing_price & df["Unit_Price_USD"].notna(),
        "Replacement SKU price",
        np.where(
            df["Unit_Price_USD"].notna(),
            "Historical SKU-region price",
            "Unavailable",
        ),
    )

    df["Estimated_Revenue_USD"] = (
        df["Units_Sold_Forecast"] * df["Unit_Price_USD"]
    )

    return df



@st.cache_data(show_spinner="Loading backtest predictions...")
def load_backtest():
    path = FROZEN / "rolling_origin_final_policy_predictions.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Origin"] = pd.to_datetime(df["Origin"], errors="coerce")

    master_path = DATA / "raw" / "sku_master.csv"
    master = pd.read_csv(master_path)

    if "Product_Family" in master.columns:
        master = master[["SKU_ID", "Product_Family"]].drop_duplicates("SKU_ID")
        df = df.merge(master, on="SKU_ID", how="left", validate="many_to_one")

    return df


@st.cache_data
def load_csv(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_json(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_stockouts():
    path = PROCESSED / "stockouts_normalized.parquet"
    if not path.exists():
        path = REPORTS / "stockout_reconciliation_details.csv"
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


# ---------------------------------------------------------
# SAFE LOAD AND REQUIRED FILE CHECKS
# ---------------------------------------------------------

required_files = [
    PROCESSED / "train_demand_features.parquet",
    PROCESSED / "test_modeling_base.parquet",
    FORECASTS / "celeris_final_demand_forecasts.csv",
    FROZEN / "rolling_origin_final_policy_predictions.csv",
]

missing_files = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]

if missing_files:
    st.error("Some required project files are missing:")
    for file in missing_files:
        st.write(f"- `{file}`")
    st.stop()

try:
    history = load_history()
    forecast = load_forecast()
    backtest = load_backtest()
except Exception as exc:
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------

st.sidebar.title("Dashboard filters")
st.sidebar.caption("Filters apply across the relevant dashboard views.")

def filter_options(df, column):
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())


families = filter_options(history, "Product_Family")
skus = sorted(
    set(filter_options(history, "SKU_ID"))
    | set(filter_options(forecast, "SKU_ID"))
)
regions = filter_options(history, "Region")
channels = filter_options(history, "Sales_Channel")
customers = filter_options(history, "Customer_Name")

selected_families = st.sidebar.multiselect(
    "Product Family", families, default=families
)
selected_skus = st.sidebar.multiselect(
    "SKU", skus, default=skus
)
selected_regions = st.sidebar.multiselect(
    "Region", regions, default=regions
)
selected_channels = st.sidebar.multiselect(
    "Sales Channel", channels, default=channels
)
selected_customers = st.sidebar.multiselect(
    "Customer", customers, default=customers
)

st.sidebar.divider()
st.sidebar.caption("Data sources are loaded from the local project folders.")
st.sidebar.caption("Backtest evaluation uses frozen prediction artifacts.")


def apply_filters(df, include_customer_channel=True):
    result = df.copy()

    selections = [
        ("Product_Family", selected_families),
        ("SKU_ID", selected_skus),
        ("Region", selected_regions),
    ]

    if include_customer_channel:
        selections += [
            ("Sales_Channel", selected_channels),
            ("Customer_Name", selected_customers),
        ]

    for column, selected in selections:
        if column in result.columns:
            result = result[
                result[column].astype(str).isin(selected)
            ]

    return result


history_filtered = apply_filters(history)
forecast_filtered = apply_filters(
    forecast, include_customer_channel=False
)
backtest_filtered = apply_filters(
    backtest, include_customer_channel=False
)

customer_channel_filter_active = (
    len(selected_channels) != len(channels)
    or len(selected_customers) != len(customers)
)


# ---------------------------------------------------------
# SHARED HELPERS
# ---------------------------------------------------------

def monthly_sum(df, date_col, value_col, label):
    if df.empty or date_col not in df or value_col not in df:
        return pd.DataFrame(columns=["Date", label])

    result = (
        df.dropna(subset=[date_col])
        .groupby(pd.Grouper(key=date_col, freq="MS"))[value_col]
        .sum()
        .reset_index()
    )
    result.columns = ["Date", label]
    return result


def wape(actual, predicted):
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return np.nan
    return np.abs(actual - predicted).sum() / denominator * 100


def bias_pct(actual, predicted):
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return np.nan
    return (predicted - actual).sum() / denominator * 100


def month_horizon(df):
    result = df.copy()
    result["Horizon_Month"] = (
        (result["Date"].dt.year - result["Origin"].dt.year) * 12
        + result["Date"].dt.month
        - result["Origin"].dt.month
    )
    return result


def empty_message(df, message="No records match the selected filters."):
    if df.empty:
        st.info(message)
        return True
    return False


# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------

overview_tab, health_tab, explorer_tab, anomaly_tab, accuracy_tab = st.tabs([
    "Executive Overview",
    "Data Health",
    "Demand Explorer",
    "Anomaly Monitor",
    "Forecast & Accuracy",
])


# =========================================================
# 1. EXECUTIVE OVERVIEW
# =========================================================

with overview_tab:
    st.subheader("Executive Overview")

    actual_total = (
        history_filtered["Units_Sold"].sum()
        if "Units_Sold" in history_filtered else 0
    )
    forecast_total = (
        forecast_filtered["Units_Sold_Forecast"].sum()
        if "Units_Sold_Forecast" in forecast_filtered else 0
    )

    forecast_months = (
        forecast_filtered["Date"].nunique()
        if not forecast_filtered.empty else 0
    )
    sku_count = (
        history_filtered["SKU_ID"].nunique()
        if "SKU_ID" in history_filtered else 0
    )

    forecast_revenue_total = (
        forecast_filtered["Estimated_Revenue_USD"].sum()
        if "Estimated_Revenue_USD" in forecast_filtered
        else 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Historical units", f"{actual_total:,.0f}")
    c2.metric("Forecast units", f"{forecast_total:,.0f}")
    c3.metric("Forecast revenue", f"${forecast_revenue_total:,.0f}")
    c4.metric("Forecast months", f"{forecast_months:,}")
    c5.metric("Selected SKUs", f"{sku_count:,}")


    st.divider()
    st.markdown("#### Interactive demand drill-down")
    st.caption(
        "Explore historical demand from product family "
        "to SKU, region and customer."
    )

    drill_data = history_filtered.copy()

    # Level 1: Product family
    family_options = sorted(
        drill_data["Product_Family"].dropna().unique().tolist()
    )
    selected_family = st.selectbox(
        "1. Product family",
        ["All"] + family_options,
        key="explorer_family",
    )

    if selected_family != "All":
        drill_data = drill_data[
            drill_data["Product_Family"] == selected_family
        ]

    # Level 2: SKU
    sku_options = sorted(
        drill_data["SKU_ID"].dropna().unique().tolist()
    )
    selected_sku = st.selectbox(
        "2. SKU",
        ["All"] + sku_options,
        key="explorer_sku",
    )

    if selected_sku != "All":
        drill_data = drill_data[
            drill_data["SKU_ID"] == selected_sku
        ]

    # Level 3: Region
    region_options = sorted(
        drill_data["Region"].dropna().unique().tolist()
    )
    selected_region = st.selectbox(
        "3. Region",
        ["All"] + region_options,
        key="explorer_region",
    )

    if selected_region != "All":
        drill_data = drill_data[
            drill_data["Region"] == selected_region
        ]

    # Level 4: Customer
    customer_options = sorted(
        drill_data["Customer_Name"].dropna().unique().tolist()
    )
    selected_customer = st.selectbox(
        "4. Customer",
        ["All"] + customer_options,
        key="explorer_customer",
    )

    if selected_customer != "All":
        drill_data = drill_data[
            drill_data["Customer_Name"] == selected_customer
        ]

    if not drill_data.empty:
        total_units = drill_data["Units_Sold"].sum()
        zero_months = (
            drill_data.loc[
                drill_data["Units_Sold"] == 0,
                ["SKU_ID", "Region", "Date"],
            ]
            .drop_duplicates()
            .shape[0]
        )

        d1, d2, d3 = st.columns(3)
        d1.metric("Historical units", f"{total_units:,.0f}")
        d2.metric("Records", f"{len(drill_data):,}")
        d3.metric("Zero-demand SKU-region months", f"{zero_months:,}")

        drill_monthly = (
            drill_data.groupby("Date")["Units_Sold"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            drill_monthly,
            x="Date",
            y="Units_Sold",
            markers=True,
            title="Historical demand at selected hierarchy level",
        )
        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Units sold",
        )
        st.plotly_chart(fig, width="stretch")

        customer_summary = (
            drill_data.groupby("Customer_Name")
            .agg(
                Units=("Units_Sold", "sum"),
                Records=("Units_Sold", "size"),
                SKU_Count=("SKU_ID", "nunique"),
            )
            .reset_index()
            .sort_values("Units", ascending=False)
            .head(20)
        )

        st.markdown("##### Customer contribution")
        st.dataframe(
            customer_summary,
            width="stretch",
            hide_index=True,
        )

        sku_summary = (
            drill_data.groupby(
                ["SKU_ID", "Region"],
                dropna=False,
            )
            .agg(
                Units=("Units_Sold", "sum"),
                Monthly_Records=("Units_Sold", "size"),
                Average_Units=("Units_Sold", "mean"),
                Zero_Unit_Months=(
                    "Units_Sold",
                    lambda x: (x == 0).sum(),
                ),
            )
            .reset_index()
            .sort_values("Units", ascending=False)
            .head(30)
        )

        st.markdown("##### SKU-region contribution")
        st.dataframe(
            sku_summary,
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No records match this drill-down selection.")


    historical_monthly = monthly_sum(
        history_filtered, "Date", "Units_Sold", "Historical Units"
    )
    future_monthly = monthly_sum(
        forecast_filtered,
        "Date",
        "Units_Sold_Forecast",
        "Forecast Units",
    )

    timeline = historical_monthly.merge(
        future_monthly, on="Date", how="outer"
    ).sort_values("Date")

    if not empty_message(timeline):
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=timeline["Date"],
            y=timeline["Historical Units"],
            mode="lines",
            name="Historical actuals",
            line=dict(width=2),
        ))

        fig.add_trace(go.Scatter(
            x=timeline["Date"],
            y=timeline["Forecast Units"],
            mode="lines",
            name="Forecast",
            line=dict(width=2, dash="dash"),
        ))

        fig.add_vline(
            x=pd.Timestamp("2026-11-01"),
            line_dash="dot",
            annotation_text="Forecast starts",
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Units",
            hovermode="x unified",
            legend_title="Series",
        )
        st.plotly_chart(fig, width="stretch")


    # -----------------------------------------------------
    # HISTORICAL AND FORECAST REVENUE TIMELINE
    # -----------------------------------------------------

    st.markdown("#### Historical and estimated forecast revenue")

    historical_revenue = monthly_sum(
        history_filtered,
        "Date",
        "Revenue_USD",
        "Historical Revenue (USD)",
    )

    future_revenue = monthly_sum(
        forecast_filtered,
        "Date",
        "Estimated_Revenue_USD",
        "Estimated Forecast Revenue (USD)",
    )

    revenue_timeline = historical_revenue.merge(
        future_revenue,
        on="Date",
        how="outer",
    ).sort_values("Date")

    if not empty_message(revenue_timeline):
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=revenue_timeline["Date"],
            y=revenue_timeline["Historical Revenue (USD)"],
            mode="lines",
            name="Historical revenue",
            line=dict(width=2),
        ))

        fig.add_trace(go.Scatter(
            x=revenue_timeline["Date"],
            y=revenue_timeline["Estimated Forecast Revenue (USD)"],
            mode="lines",
            name="Estimated forecast revenue",
            line=dict(width=2, dash="dash"),
        ))

        fig.add_vline(
            x=pd.Timestamp("2026-11-01"),
            line_dash="dot",
            annotation_text="Forecast starts",
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Revenue (USD)",
            hovermode="x unified",
            legend_title="Series",
        )

        st.plotly_chart(fig, width="stretch")

    price_coverage = forecast_filtered["Unit_Price_USD"].notna().sum()
    forecast_rows = len(forecast_filtered)

    st.caption(
        f"Forecast revenue pricing coverage: "
        f"{price_coverage:,} of {forecast_rows:,} rows. "
        "Established SKUs use their latest observed SKU-region price; "
        "cold-start SKUs use the documented replacement SKU price. "
        "Future price changes and surcharges are not modeled."
    )


    if customer_channel_filter_active:
        st.warning(
            "Forecasts are produced at SKU-region-month level, not "
            "customer or sales-channel level. The forecast above therefore "
            "does not apply the selected customer/channel filters. "
            "Historical demand does apply them."
        )

    st.divider()
    st.markdown("#### Historical demand mix")

    mix_col1, mix_col2, mix_col3 = st.columns(3)

    with mix_col1:
        if "Product_Family" in history_filtered.columns:
            family_mix = (
                history_filtered.groupby("Product_Family")["Units_Sold"]
                .sum().reset_index()
                .sort_values("Units_Sold", ascending=False)
            )
            if not family_mix.empty:
                fig = px.pie(
                    family_mix,
                    names="Product_Family",
                    values="Units_Sold",
                    title="Demand by product family",
                    hole=0.4,
                )
                st.plotly_chart(fig, width="stretch")

    with mix_col2:
        if "Region" in history_filtered.columns:
            region_mix = (
                history_filtered.groupby("Region")["Units_Sold"]
                .sum().reset_index()
                .sort_values("Units_Sold", ascending=False)
            )
            if not region_mix.empty:
                fig = px.pie(
                    region_mix,
                    names="Region",
                    values="Units_Sold",
                    title="Demand by region",
                    hole=0.4,
                )
                st.plotly_chart(fig, width="stretch")

    with mix_col3:
        if "Sales_Channel" in history_filtered.columns:
            channel_data = history_filtered[
                ["Sales_Channel", "Units_Sold"]
            ].copy()

            channel_keys = (
                channel_data["Sales_Channel"]
                .fillna("Unknown")
                .astype(str)
                .str.strip()
                .str.casefold()
                .str.replace(r"[\\s\\-_]+", " ", regex=True)
            )

            channel_aliases = {
                "direct oem": "Direct OEM",
                "oem direct": "Direct OEM",

                "tier 1 distributor": "Tier-1 Distributor",
                "t1 distributor": "Tier-1 Distributor",

                "aftermarket": "Aftermarket",
                "after market": "Aftermarket",
                "export": "Export",
            }

            channel_data["Sales_Channel_Normalized"] = (
                channel_keys.map(channel_aliases)
                .fillna(channel_keys.str.title())
            )

            channel_mix = (
                channel_data
                .groupby("Sales_Channel_Normalized")["Units_Sold"]
                .sum()
                .reset_index()
                .sort_values("Units_Sold", ascending=False)
            )

            if not channel_mix.empty:
                fig = px.pie(
                    channel_mix,
                    names="Sales_Channel_Normalized",
                    values="Units_Sold",
                    title="Demand by sales channel",
                    hole=0.4,
                )
                st.plotly_chart(fig, width="stretch")

    st.divider()
    st.divider()
    st.markdown("#### Forecast method composition")

    full_method_counts = (
        forecast["Forecast_Method"]
        .value_counts()
        .rename_axis("Forecast Method")
        .reset_index(name="Rows")
    )

    filtered_method_counts = (
        forecast_filtered["Forecast_Method"]
        .value_counts()
        .rename_axis("Forecast Method")
        .reset_index(name="Rows")
    )

    st.markdown("##### Full forecast coverage")
    st.dataframe(
        full_method_counts,
        width="stretch",
        hide_index=True,
    )

    st.markdown("##### Coverage after selected filters")
    st.dataframe(
        filtered_method_counts,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Full forecast coverage is independent of sidebar filters. "
        "Filtered coverage reflects the selected product family, SKU "
        "and region. Forecasts are generated at SKU-region-month "
        "granularity, not customer or sales-channel granularity."
    )


# =========================================================
# 2. DATA HEALTH
# =========================================================

with health_tab:
    st.subheader("Data Health and Cleaning Audit")

    cleaning = load_json("reports/cleaning_report.json")
    profile = load_json("reports/data_profile.json")

    if cleaning:
        input_rows = cleaning.get("input_rows", 0)
        clean_rows = cleaning.get("clean_rows", 0)
        quarantine_rows = cleaning.get("quarantined_rows", 0)

        a, b, c, d = st.columns(4)
        a.metric("Raw input rows", f"{input_rows:,.0f}")
        b.metric(
            "Duplicate IDs removed",
            f"{cleaning.get('duplicate_record_id_rows_removed', 0):,}",
        )
        c.metric(
            "Clean rows",
            f"{clean_rows:,}",
        )
        d.metric(
            "Quarantined rows",
            f"{quarantine_rows:,}",
        )




        st.markdown("#### Before vs after cleaning")

        comparison = pd.DataFrame({
            "Stage": [
                "Raw input",
                "After cleaning",
                "Quarantined",
                "Rows removed or excluded",
            ],
            "Rows": [
                input_rows,
                clean_rows,
                quarantine_rows,
                input_rows - clean_rows - quarantine_rows,
            ],
        })

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
        )

        fig = px.bar(
            comparison,
            x="Stage",
            y="Rows",
            title="Training data: before and after cleaning",
            text="Rows",
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Cleaning activity")

        cleaning_items = {
            "Duplicate Record_ID rows removed":
                cleaning.get("duplicate_record_id_rows_removed", 0),
            "Units inferred from revenue / price":
                cleaning.get("units_inferred_from_revenue_and_price", 0),
            "Missing units after inference":
                cleaning.get("missing_units_after_inference", 0),
            "Rows with missing business key":
                cleaning.get("rows_with_missing_business_key", 0),
            "Out-of-scope dates":
                cleaning.get("out_of_scope_dates", 0),
            "Quarantined rows":
                cleaning.get("quarantined_rows", 0),
        }

        activity = pd.DataFrame(
            list(cleaning_items.items()),
            columns=["Cleaning measure", "Rows"],
        )

        fig = px.bar(
            activity.sort_values("Rows"),
            x="Rows",
            y="Cleaning measure",
            orientation="h",
            title="Data cleaning and exception counts",
            text="Rows",
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(activity, width="stretch", hide_index=True)

    else:
        st.warning("reports/cleaning_report.json was not found.")

    st.divider()
    st.markdown("#### Source file profile")

    if profile and "files" in profile:
        profile_rows = []
        for item in profile["files"]:
            profile_rows.append({
                "File": item.get("file"),
                "Rows": item.get("rows"),
                "Columns": item.get("columns"),
                "Duplicate rows": item.get("duplicate_rows"),
                "Missing cells": sum(
                    item.get("missing_by_column", {}).values()
                ),
            })

        st.dataframe(
            pd.DataFrame(profile_rows),
            width="stretch",
            hide_index=True,
        )

        selected_file = st.selectbox(
            "Inspect missing values by source file",
            [x["file"] for x in profile["files"]],
        )

        selected_profile = next(
            x for x in profile["files"]
            if x["file"] == selected_file
        )

        missing_by_column = selected_profile.get(
            "missing_by_column", {}
        )
        missing_df = pd.DataFrame(
            list(missing_by_column.items()),
            columns=["Column", "Missing values"],
        )

        if not missing_df.empty:
            fig = px.bar(
                missing_df.sort_values("Missing values"),
                x="Missing values",
                y="Column",
                orientation="h",
                title=f"Missing values: {selected_file}",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.success("No missing values reported for this file.")

    st.divider()
    st.markdown("#### Data quality interpretation")
    st.write(
        "- Duplicate Record_IDs were removed during cleaning.\n"
        "- Some missing units were inferred from revenue and unit price "
        "where the evidence supported the calculation.\n"
        "- Remaining missing targets and missing business keys were "
        "quarantined rather than silently imputed.\n"
        "- Out-of-scope dates were excluded from the clean modelling data."
    )


# =========================================================
# 3. DEMAND EXPLORER
# =========================================================

with explorer_tab:
    st.subheader("Demand Explorer")

    if empty_message(history_filtered):
        st.stop()

    explorer_col1, explorer_col2 = st.columns(2)

    with explorer_col1:
        if "Product_Family" in history_filtered.columns:
            family_trend = (
                history_filtered.groupby(
                    ["Date", "Product_Family"]
                )["Units_Sold"].sum().reset_index()
            )
            fig = px.line(
                family_trend,
                x="Date",
                y="Units_Sold",
                color="Product_Family",
                title="Monthly demand by product family",
            )
            st.plotly_chart(fig, width="stretch")

    with explorer_col2:
        if "Region" in history_filtered.columns:
            region_trend = (
                history_filtered.groupby(
                    ["Date", "Region"]
                )["Units_Sold"].sum().reset_index()
            )
            fig = px.line(
                region_trend,
                x="Date",
                y="Units_Sold",
                color="Region",
                title="Monthly demand by region",
            )
            st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("#### Calendar seasonality")

    seasonal = (
        history_filtered.groupby("Month")["Units_Sold"]
        .agg(["mean", "median", "sum"])
        .reset_index()
    )

    if not seasonal.empty:
        seasonal["Month Name"] = pd.to_datetime(
            seasonal["Month"], format="%m"
        ).dt.strftime("%b")

        fig = px.bar(
            seasonal,
            x="Month Name",
            y="mean",
            title="Average monthly units by calendar month",
            labels={"mean": "Average units"},
        )
        st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("#### Zero-demand and lifecycle profile")

    zero_col1, zero_col2 = st.columns(2)

    with zero_col1:
        zero_share = (
            (history_filtered["Units_Sold"] == 0).mean() * 100
            if len(history_filtered) else 0
        )
        st.metric("Zero-unit row share", f"{zero_share:.2f}%")

        if "Lifecycle_Status" in history_filtered.columns:
            lifecycle = (
                history_filtered.groupby("Lifecycle_Status")
                .agg(
                    Rows=("SKU_ID", "size"),
                    Total_Units=("Units_Sold", "sum"),
                    Unique_SKUs=("SKU_ID", "nunique"),
                )
                .reset_index()
            )
            st.dataframe(
                lifecycle, width="stretch", hide_index=True
            )

    with zero_col2:
        if "Lifecycle_Status" in history_filtered.columns:
            lifecycle_mix = (
                history_filtered.groupby("Lifecycle_Status")["Units_Sold"]
                .sum().reset_index()
            )
            fig = px.pie(
                lifecycle_mix,
                names="Lifecycle_Status",
                values="Units_Sold",
                title="Historical units by lifecycle status",
                hole=0.4,
            )
            st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("#### Customer and SKU drill-down")

    if "Customer_Name" in history_filtered.columns:
        customer_summary = (
            history_filtered.groupby("Customer_Name")
            .agg(
                Units=("Units_Sold", "sum"),
                Records=("Units_Sold", "size"),
                SKU_Count=("SKU_ID", "nunique"),
            )
            .reset_index()
            .sort_values("Units", ascending=False)
            .head(20)
        )
        st.markdown("Top 20 customers by historical units")
        st.dataframe(
            customer_summary, width="stretch", hide_index=True
        )

    sku_summary = (
        history_filtered.groupby(
            ["SKU_ID", "Region"], dropna=False
        )
        .agg(
            Units=("Units_Sold", "sum"),
            Monthly_Records=("Units_Sold", "size"),
            Average_Units=("Units_Sold", "mean"),
            Zero_Unit_Months=("Units_Sold", lambda x: (x == 0).sum()),
        )
        .reset_index()
        .sort_values("Units", ascending=False)
        .head(30)
    )

    st.markdown("Top 30 SKU-region combinations")
    st.dataframe(sku_summary, width="stretch", hide_index=True)


# =========================================================
# 4. ANOMALY MONITOR
# =========================================================

with anomaly_tab:
    st.subheader("Anomaly and Exception Monitor")
    st.caption(
        "Audit records are evidence for review. They are not all confirmed "
        "errors and are not automatically corrected by this dashboard."
    )

    scaling = load_csv("reports/quantity_scaling_consolidated_audit.csv")
    evidence = load_csv(
        "reports/quantity_correction_candidates_10x_evidence_tiers.csv"
    )
    stockouts = load_stockouts()
    missing_months = load_csv("reports/missing_month_semantics.csv")
    missing_context = load_csv("reports/missing_month_context.csv")
    validation_anomalies = load_csv(
        "reports/final_validation_anomaly_classification.csv"
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Quantity scaling review rows", f"{len(scaling):,}")
    s2.metric("Evidence-tier candidates", f"{len(evidence):,}")
    s3.metric("Stockout records", f"{len(stockouts):,}")
    s4.metric("Missing-month cases", f"{len(missing_months):,}")

    st.divider()
    st.markdown("#### Quantity scaling review")

    if not scaling.empty:
        if "Proposed_Disposition" in scaling.columns:
            disposition_counts = (
                scaling["Proposed_Disposition"]
                .value_counts(dropna=False)
                .rename_axis("Proposed disposition")
                .reset_index(name="Rows")
            )
            fig = px.bar(
                disposition_counts,
                x="Proposed disposition",
                y="Rows",
                title="Quantity scaling proposed dispositions",
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(
                disposition_counts,
                width="stretch",
                hide_index=True,
            )

        st.markdown("**Evidence-tier candidates**")
        if not evidence.empty:
            tier_counts = (
                evidence["Evidence_Tier"]
                .value_counts()
                .rename_axis("Evidence tier")
                .reset_index(name="Rows")
            )
            st.dataframe(
                tier_counts, width="stretch", hide_index=True
            )

            st.dataframe(
                evidence.head(100),
                width="stretch",
                hide_index=True,
            )

        st.caption(
            "The 224 evidence-tier candidates include strong quantity "
            "scaling evidence and cases requiring individual review. "
            "Recorded values remain unchanged pending review."
        )
    else:
        st.info("Quantity scaling consolidated audit not found.")

    st.divider()
    st.markdown("#### Stockout and service-level monitor")

    if not stockouts.empty:
        if "Date" in stockouts.columns:
            stockouts["Date"] = pd.to_datetime(
                stockouts["Date"], errors="coerce"
            )

        stockout_cols = st.columns(3)

        if "Lost_Units" in stockouts.columns:
            stockout_cols[0].metric(
                "Recorded lost units",
                f"{stockouts['Lost_Units'].sum():,.0f}",
            )
        if "Fill_Rate_Pct" in stockouts.columns:
            stockout_cols[1].metric(
                "Average fill rate",
                f"{stockouts['Fill_Rate_Pct'].mean():.1f}%",
            )
        if "Stockout_Days" in stockouts.columns:
            stockout_cols[2].metric(
                "Recorded stockout days",
                f"{stockouts['Stockout_Days'].sum():,.0f}",
            )

        if "Reason" in stockouts.columns:
            reason_counts = (
                stockouts["Reason"].value_counts()
                .rename_axis("Reason")
                .reset_index(name="Records")
            )
            fig = px.bar(
                reason_counts,
                x="Records",
                y="Reason",
                orientation="h",
                title="Stockout records by reason",
            )
            st.plotly_chart(fig, width="stretch")

        st.dataframe(
            stockouts.head(100),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Lost_Units and fill rate describe the supplied stockout "
            "records. They should not be interpreted as reconstructed "
            "unconstrained demand."
        )
    else:
        st.info("Stockout records not found.")

    st.divider()
    st.markdown("#### Missing-month classification")

    if not missing_months.empty:
        if "Missing_Month_Type" in missing_months.columns:
            gap_counts = (
                missing_months["Missing_Month_Type"]
                .value_counts()
                .rename_axis("Missing-month type")
                .reset_index(name="Cases")
            )
            fig = px.bar(
                gap_counts,
                x="Cases",
                y="Missing-month type",
                orientation="h",
                title="Missing-month cases by classification",
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(
                gap_counts, width="stretch", hide_index=True
            )

        st.dataframe(
            missing_months.head(100),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "A missing sales record is not automatically a zero-demand "
            "month. Review the classification and supporting context."
        )
    else:
        st.info("Missing-month audit not found.")

    st.divider()
    st.markdown("#### Final validation anomaly classifications")

    if not validation_anomalies.empty:
        st.dataframe(
            validation_anomalies,
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "This is the final validation anomaly classification file, "
            "not the complete historical anomaly register."
        )
    else:
        st.info("Final validation anomaly classification not found.")




    st.divider()
    st.markdown("#### Historical demand with flagged anomalies")
    st.caption(
        "The chart overlays validation observations classified as "
        "potential anomalies. Original recorded units are preserved."
    )

    if (
        not history_filtered.empty
        and not validation_anomalies.empty
        and {"Date", "SKU_ID", "Region", "Recorded_Units",
             "Evidence_Classification", "Recommended_Action"}
            .issubset(validation_anomalies.columns)
    ):
        anomaly_skus = sorted(
            history_filtered["SKU_ID"].dropna().unique().tolist()
        )

        if anomaly_skus:
            selected_anomaly_sku = st.selectbox(
                "Anomaly monitor — SKU",
                anomaly_skus,
                key="anomaly_monitor_sku",
            )

            anomaly_history = history_filtered[
                history_filtered["SKU_ID"] == selected_anomaly_sku
            ].copy()

            anomaly_regions = sorted(
                anomaly_history["Region"].dropna().unique().tolist()
            )

            if anomaly_regions:
                selected_anomaly_region = st.selectbox(
                    "Anomaly monitor — Region",
                    anomaly_regions,
                    key="anomaly_monitor_region",
                )

                anomaly_history = anomaly_history[
                    anomaly_history["Region"] == selected_anomaly_region
                ].sort_values("Date")

                anomaly_records = validation_anomalies.copy()
                anomaly_records["Date"] = pd.to_datetime(
                    anomaly_records["Date"], errors="coerce"
                )

                anomaly_records = anomaly_records[
                    (anomaly_records["SKU_ID"] == selected_anomaly_sku)
                    & (anomaly_records["Region"] == selected_anomaly_region)
                ].copy()

                fig = px.line(
                    anomaly_history,
                    x="Date",
                    y="Units_Sold",
                    markers=True,
                    title=(
                        f"Historical demand and flagged observations — "
                        f"{selected_anomaly_sku}, {selected_anomaly_region}"
                    ),
                )

                if not anomaly_records.empty:
                    fig.add_scatter(
                        x=anomaly_records["Date"],
                        y=anomaly_records["Recorded_Units"],
                        mode="markers",
                        name="Flagged validation anomaly",
                        marker=dict(
                            symbol="x",
                            size=13,
                            color="red",
                            line=dict(width=2),
                        ),
                        text=anomaly_records["Evidence_Classification"],
                        hovertemplate=(
                            "Date: %{x|%Y-%m}<br>"
                            "Recorded units: %{y:,.0f}<br>"
                            "Classification: %{text}<extra></extra>"
                        ),
                    )
                else:
                    st.info(
                        "No classified validation anomalies for this "
                        "SKU-region pair."
                    )

                st.plotly_chart(fig, width="stretch")

                if not anomaly_records.empty:
                    display_columns = [
                        "Date",
                        "Record_ID",
                        "Recorded_Units",
                        "Implied_Units",
                        "Evidence_Classification",
                        "Recommended_Action",
                        "Correction_Status",
                    ]
                    display_columns = [
                        c for c in display_columns
                        if c in anomaly_records.columns
                    ]

                    st.markdown("**Flagged observations and recommended actions**")
                    st.dataframe(
                        anomaly_records[display_columns].sort_values("Date"),
                        width="stretch",
                        hide_index=True,
                    )
    else:
        st.info(
            "Historical demand or validation anomaly fields are "
            "unavailable for the time-series overlay."
        )

# =========================================================
# 5. FORECAST AND ACCURACY
# =========================================================

with accuracy_tab:
    st.subheader("Forecast and Backtest Accuracy")

    st.markdown("#### Final 19-month forecast")

    forecast_kpis = st.columns(4)
    forecast_kpis[0].metric(
        "Forecast rows", f"{len(forecast_filtered):,}"
    )
    forecast_kpis[1].metric(
        "Forecast months",
        f"{forecast_filtered['Date'].nunique():,}"
        if not forecast_filtered.empty else "0",
    )
    forecast_kpis[2].metric(
        "Established rows",
        f"{(forecast_filtered['Pair_Type'] == 'ESTABLISHED').sum():,}"
        if "Pair_Type" in forecast_filtered else "0",
    )
    forecast_kpis[3].metric(
        "Cold-start rows",
        f"{(forecast_filtered['Pair_Type'] == 'COLD_START').sum():,}"
        if "Pair_Type" in forecast_filtered else "0",
    )

    if customer_channel_filter_active:
        st.warning(
            "Customer and sales-channel filters are not applicable to "
            "the forecast output. Forecast results below use the selected "
            "family, SKU and region filters only."
        )

    if not forecast_filtered.empty:
        forecast_monthly = (
            forecast_filtered.groupby("Date")["Units_Sold_Forecast"]
            .sum().reset_index()
        )
        fig = px.line(
            forecast_monthly,
            x="Date",
            y="Units_Sold_Forecast",
            markers=True,
            title="Monthly forecast total",
        )
        st.plotly_chart(fig, width="stretch")

        if "Forecast_Method" in forecast_filtered.columns:
            method_summary = (
                forecast_filtered.groupby(
                    ["Forecast_Method", "Pair_Type"]
                )
                .agg(
                    Rows=("Units_Sold_Forecast", "size"),
                    Forecast_Units=("Units_Sold_Forecast", "sum"),
                    Average_Forecast=("Units_Sold_Forecast", "mean"),
                )
                .reset_index()
            )
            st.dataframe(
                method_summary,
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.markdown("#### Frozen rolling-origin backtest")

    if backtest.empty:
        st.warning("Frozen backtest prediction file not found.")
    else:
        required_backtest_cols = {
            "Units_Sold", "Hybrid_Forecast", "Forecast",
            "Date", "Origin", "SKU_ID", "Region",
        }

        if not required_backtest_cols.issubset(backtest.columns):
            st.error(
                "Backtest file is missing required columns: "
                + ", ".join(sorted(
                    required_backtest_cols - set(backtest.columns)
                ))
            )
        else:
            bt = backtest_filtered.copy()
            bt = bt.dropna(
                subset=["Units_Sold", "Hybrid_Forecast", "Forecast"]
            )

            if not bt.empty:
                # Keep established and cold-start performance separate.
                if "Pair_Type" not in bt.columns:
                    bt["Pair_Type"] = "UNKNOWN"
                bt["Pair_Type"] = bt["Pair_Type"].fillna("UNKNOWN")

                def metric_row(label, group):
                    actual = group["Units_Sold"].to_numpy()
                    hybrid = group["Hybrid_Forecast"].to_numpy()
                    recursive = group["Forecast"].to_numpy()

                    is_cold_start = str(label).upper() == "COLD_START"

                    if is_cold_start:
                        hybrid_bias = float((hybrid - actual).sum())
                        recursive_bias = float((recursive - actual).sum())
                        bias_unit = "units"
                    else:
                        hybrid_bias = bias_pct(actual, hybrid)
                        recursive_bias = bias_pct(actual, recursive)
                        bias_unit = "%"

                    return {
                        "Pair type": label,
                        "Rows": len(group),
                        "Hybrid WAPE %": wape(actual, hybrid),
                        "Recursive WAPE %": wape(actual, recursive),
                        "Hybrid net bias": hybrid_bias,
                        "Recursive net bias": recursive_bias,
                        "Bias unit": bias_unit,
                    }

                pair_groups = {
                    str(pair_type): group
                    for pair_type, group in bt.groupby("Pair_Type")
                }

                established = pair_groups.get(
                    "ESTABLISHED", bt.iloc[0:0]
                )
                cold_start = pair_groups.get(
                    "COLD_START", bt.iloc[0:0]
                )

                established_wape = (
                    wape(
                        established["Units_Sold"].to_numpy(),
                        established["Hybrid_Forecast"].to_numpy(),
                    )
                    if not established.empty else np.nan
                )

                cold_start_wape = (
                    wape(
                        cold_start["Units_Sold"].to_numpy(),
                        cold_start["Hybrid_Forecast"].to_numpy(),
                    )
                    if not cold_start.empty else np.nan
                )

                overall_wape = wape(
                    bt["Units_Sold"].to_numpy(),
                    bt["Hybrid_Forecast"].to_numpy(),
                )

                st.markdown("##### Primary model performance")

                k1, k2, k3 = st.columns(3)

                k1.metric(
                    "Established WAPE",
                    f"{established_wape:.2f}%"
                    if pd.notna(established_wape) else "N/A",
                    help="Hybrid WAPE for established SKU-region pairs only.",
                )

                k2.metric(
                    "Cold-start WAPE",
                    f"{cold_start_wape:,.2f}%"
                    if pd.notna(cold_start_wape) else "N/A",
                    help="Hybrid WAPE for cold-start SKU-region pairs only.",
                )

                k3.metric(
                    "Overall WAPE",
                    f"{overall_wape:.2f}%"
                    if pd.notna(overall_wape) else "N/A",
                    help="Hybrid WAPE across all selected pair types.",
                )

                if not cold_start.empty:
                    st.warning(
                        "Cold-start performance is reported separately "
                        "because its error profile differs substantially "
                        "from established SKU-region pairs. Do not interpret "
                        "the overall WAPE as established-pair performance."
                    )

                pair_rows = [metric_row("ALL PAIRS", bt)]

                for pair_type, group in bt.groupby("Pair_Type"):
                    pair_rows.append(metric_row(pair_type, group))

                st.markdown("##### Detailed accuracy by pair type")

                pair_metrics = pd.DataFrame(pair_rows)
                st.dataframe(
                    pair_metrics.round(2),
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    "Metrics are recalculated on the currently selected "
                    "SKU, family and region subset of frozen predictions. "
                    "Customer and sales-channel filters do not apply. "
                    "The frozen evaluation artifacts are not modified."
                )

                st.markdown("##### Accuracy by evaluation origin")

                origin_rows = []
                for (origin, pair_type), group in bt.groupby(
                    ["Origin", "Pair_Type"]
                ):
                    row = metric_row(pair_type, group)
                    origin_rows.append({
                        "Origin": origin.strftime("%Y-%m"),
                        **{k: v for k, v in row.items() if k != "Pair type"},
                        "Pair type": pair_type,
                    })

                origin_metrics = pd.DataFrame(origin_rows)
                st.dataframe(
                    origin_metrics.round(2),
                    width="stretch",
                    hide_index=True,
                )

                st.markdown("##### Accuracy by forecast horizon")

                bt_horizon = month_horizon(bt)
                horizon_rows = []

                for (horizon, pair_type), group in bt_horizon.groupby(
                    ["Horizon_Month", "Pair_Type"]
                ):
                    row = metric_row(pair_type, group)
                    horizon_rows.append({
                        "Horizon month": int(horizon),
                        **{k: v for k, v in row.items() if k != "Pair type"},
                        "Pair type": pair_type,
                    })

                horizon_metrics = pd.DataFrame(horizon_rows)
                st.dataframe(
                    horizon_metrics.round(2),
                    width="stretch",
                    hide_index=True,
                )

                if not horizon_metrics.empty:
                    chart_order = ["ESTABLISHED", "COLD_START"]

                    for pair_type in chart_order:
                        chart_data = horizon_metrics[
                            horizon_metrics["Pair type"] == pair_type
                        ].sort_values("Horizon month")

                        if chart_data.empty:
                            continue

                        if pair_type == "ESTABLISHED":
                            chart_title = (
                                "Established pairs: Hybrid WAPE by forecast horizon"
                            )
                        else:
                            chart_title = (
                                "Cold-start pairs: Hybrid WAPE by forecast horizon"
                            )

                        fig = px.line(
                            chart_data,
                            x="Horizon month",
                            y="Hybrid WAPE %",
                            markers=True,
                            title=chart_title,
                        )

                        fig.update_layout(
                            xaxis_title="Forecast horizon (months)",
                            yaxis_title="Hybrid WAPE (%)",
                            showlegend=False,
                        )

                        st.plotly_chart(fig, width="stretch")

                st.markdown("##### Accuracy by product family")

                if "Product_Family" in bt.columns:
                    family_rows = []

                    for (family, pair_type), group in bt.groupby(
                        ["Product_Family", "Pair_Type"],
                        dropna=False,
                    ):
                        row = metric_row(pair_type, group)
                        family_rows.append({
                            "Product family": family,
                            **{k: v for k, v in row.items() if k != "Pair type"},
                            "Pair type": pair_type,
                        })

                    family_metrics = pd.DataFrame(family_rows)
                    st.dataframe(
                        family_metrics.round(2),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info(
                        "Product-family metadata is unavailable "
                        "in the frozen prediction data."
                    )

                st.markdown("##### Accuracy by region")

                region_rows = []

                for (region, pair_type), group in bt.groupby(
                    ["Region", "Pair_Type"],
                    dropna=False,
                ):
                    row = metric_row(pair_type, group)
                    region_rows.append({
                        "Region": region,
                        **{k: v for k, v in row.items() if k != "Pair type"},
                        "Pair type": pair_type,
                    })

                region_metrics = pd.DataFrame(region_rows)
                st.dataframe(
                    region_metrics.round(2),
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    "Net bias = forecast minus actual demand. "
                    "Established and all-pair results report net bias "
                    "as a percentage of absolute actual demand. "
                    "Cold-start results report total net bias in units. "
                    "Positive values indicate overforecasting; "
                    "negative values indicate underforecasting."
                )

            else:
                st.info("No backtest rows match the selected filters.")

    st.divider()
    st.markdown("#### Evaluation methodology")

    methodology_path = REPORTS / "FINAL_EVALUATION_METHODOLOGY.md"
    if methodology_path.exists():
        st.caption(
            "The dashboard reads the frozen prediction artifacts. "
            "It does not retrain models or rerun the backtest."
        )
        with st.expander("Read evaluation methodology"):
            st.markdown(
                methodology_path.read_text(encoding="utf-8")
            )
    else:
        st.info(
            "The methodology document was not found at "
            "reports/FINAL_EVALUATION_METHODOLOGY.md."
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()
st.caption(
    "Celeris Demand Intelligence Dashboard | "
    "Read-only analytics layer | Forecasts and frozen backtest artifacts "
    "are not modified by this application."
)
