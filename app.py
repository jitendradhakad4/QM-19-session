"""Interactive Management Decision-Support Web Application (Streamlit).

Analyzes e-commerce order profitability, diagnoses margin erosion drivers,
supports segment filtering, and provides counterfactual What-If and Goal-Seeking
analysis strictly in session memory without persisting uploaded data.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DataValidationError,
    GoalSeekConfig,
    ScenarioConfig,
    compute_delivery_performance_summary,
    compute_discount_band_summary,
    compute_kpis,
    compute_return_reason_summary,
    compute_segment_summary,
    compute_sensitivity_tornado,
    compute_waterfall_data,
    generate_management_insights,
    load_and_clean_csv,
    rank_intervention_priorities,
    simulate_scenario,
    solve_goal_seek,
)


st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling compatible with both light and dark themes
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        background-color: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


_DATA_STATE_KEYS = (
    "dataset_df",
    "dataset_sig",
    "dataset_name",
    "quality_report",
    "upload_error",
)

_FILTER_KEY_PREFIX = "flt_"
_SCENARIO_KEY_PREFIX = "scn_"
_GOAL_KEY_PREFIX = "goal_"


def _clear_keys_with_prefix(prefixes: tuple[str, ...]) -> None:
    for key in list(st.session_state.keys()):
        if key.startswith(prefixes):
            del st.session_state[key]


def _clear_upload_state() -> None:
    for key in _DATA_STATE_KEYS:
        st.session_state.pop(key, None)
    _clear_keys_with_prefix((_FILTER_KEY_PREFIX, _SCENARIO_KEY_PREFIX, _GOAL_KEY_PREFIX))


def _reset_scenario_controls() -> None:
    st.session_state["scn_scope_dim"] = "All"
    st.session_state["scn_scope_vals"] = []
    st.session_state["scn_disc_cap"] = 100.0
    st.session_state["scn_disc_shift"] = 0.0
    st.session_state["scn_elasticity"] = 0.0
    st.session_state["scn_ret_red"] = 0.0
    st.session_state["scn_cogs_chg"] = 0.0
    st.session_state["scn_deliv_chg"] = 0.0
    st.session_state["scn_ret_hand_chg"] = 0.0
    st.session_state["scn_salvage"] = 0.0


def _fmt_inr(val: float) -> str:
    if pd.isna(val):
        return "N/A"
    sign = "-" if val < 0 else ""
    return f"{sign}₹{abs(val):,.0f}"


def _fmt_inr_compact(val: float) -> str:
    if pd.isna(val):
        return "N/A"
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f} Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.2f} L"
    return f"{sign}₹{av:,.0f}"


def _sync_uploaded_file(uploaded_file: Any) -> None:
    """Manage session-isolated upload state and clear state on removal/replacement."""
    if uploaded_file is None:
        if "dataset_sig" in st.session_state or "upload_error" in st.session_state:
            _clear_upload_state()
        return

    file_bytes = uploaded_file.getvalue()
    sig = (uploaded_file.name, len(file_bytes), hashlib.sha256(file_bytes).digest())
    if st.session_state.get("dataset_sig") == sig:
        return

    # New or replaced upload: clear previous derived/filter/scenario state first
    _clear_upload_state()
    st.session_state["dataset_sig"] = sig
    st.session_state["dataset_name"] = uploaded_file.name
    try:
        df, quality_report = load_and_clean_csv(file_bytes)
        st.session_state["dataset_df"] = df
        st.session_state["quality_report"] = quality_report
        _reset_scenario_controls()
    except DataValidationError as exc:
        st.session_state["upload_error"] = str(exc)
    except Exception as exc:
        st.session_state["upload_error"] = f"Unexpected error reading CSV: {exc}"


def _render_landing_instructions() -> None:
    st.title("📊 E-Commerce Profitability Decision-Support Dashboard")
    st.warning(
        "**Public Classroom Application Notice:** Please do **not** upload confidential, "
        "proprietary, or personally identifiable customer data. Uploaded CSV files are processed "
        "strictly in server memory for your current session only and are automatically cleared "
        "when removed or replaced."
    )
    st.info(
        "👈 **Get started:** Use the **Upload Orders CSV** control in the left sidebar to upload "
        "any compatible e-commerce order dataset (`.csv`, any filename)."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What This Application Helps Management Answer")
        st.markdown(
            """
            - **Financial Reconciliation:** How Gross Sales convert into Net Sales, Realized Revenue (after returns), Costs, and Contribution Profit.
            - **Margin Erosion Drivers:** Which categories, products, campaigns, channels, cities, or discount tiers drive losses.
            - **Operational Bottlenecks:** How return reasons and late deliveries relate to profitability and customer ratings.
            - **What-If & Goal Seeking:** How pricing guardrails, return reduction, or cost efficiencies could close a target profit or margin gap.
            """
        )
    with col2:
        st.subheader("Required CSV Columns")
        st.caption("Columns may appear in any order; optional columns (`Order_Hour`, `Delivery_Distance_km`, `Return_Reason`, `Customer_Rating`) are supported when present.")
        st.code(", ".join(REQUIRED_COLUMNS), language="text")


def _render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render dynamic segment filters in the sidebar and return the filtered DataFrame."""
    st.sidebar.markdown("---")
    col_hdr, col_btn = st.sidebar.columns([2, 1])
    col_hdr.subheader("Segment Filters")
    if col_btn.button("Reset", key="reset_filters_btn", help="Reset all segment filters"):
        _clear_keys_with_prefix((_FILTER_KEY_PREFIX,))
        st.rerun()

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()

    date_val = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{_FILTER_KEY_PREFIX}dates",
    )
    if isinstance(date_val, tuple) and len(date_val) == 2:
        start_d, end_d = date_val
    elif isinstance(date_val, (list, tuple)) and len(date_val) == 1:
        start_d = end_d = date_val[0]
    else:
        start_d = end_d = date_val

    cities = sorted(df["City"].unique().tolist())
    sel_cities = st.sidebar.multiselect("City", options=cities, default=[], key=f"{_FILTER_KEY_PREFIX}cities", placeholder="All cities")

    categories = sorted(df["Category"].unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", options=categories, default=[], key=f"{_FILTER_KEY_PREFIX}cats", placeholder="All categories")

    avail_prods_df = df if not sel_cats else df[df["Category"].isin(sel_cats)]
    products = sorted(avail_prods_df["Product"].unique().tolist())
    sel_prods = st.sidebar.multiselect("Product", options=products, default=[], key=f"{_FILTER_KEY_PREFIX}prods", placeholder="All products")

    channels = sorted(df["Sales_Channel"].unique().tolist())
    sel_channels = st.sidebar.multiselect("Sales Channel", options=channels, default=[], key=f"{_FILTER_KEY_PREFIX}channels", placeholder="All channels")

    campaigns = sorted(df["Campaign"].unique().tolist())
    sel_campaigns = st.sidebar.multiselect("Campaign", options=campaigns, default=[], key=f"{_FILTER_KEY_PREFIX}campaigns", placeholder="All campaigns")

    ret_filter = st.sidebar.selectbox(
        "Return Status",
        options=["All", "Kept (Not Returned)", "Returned Only"],
        key=f"{_FILTER_KEY_PREFIX}ret",
    )
    deliv_filter = st.sidebar.selectbox(
        "Delivery Performance",
        options=["All", "On-Time Only", "Late Only"],
        key=f"{_FILTER_KEY_PREFIX}deliv",
    )

    mask = (df["Order_Date"].dt.date >= start_d) & (df["Order_Date"].dt.date <= end_d)
    if sel_cities:
        mask &= df["City"].isin(sel_cities)
    if sel_cats:
        mask &= df["Category"].isin(sel_cats)
    if sel_prods:
        mask &= df["Product"].isin(sel_prods)
    if sel_channels:
        mask &= df["Sales_Channel"].isin(sel_channels)
    if sel_campaigns:
        mask &= df["Campaign"].isin(sel_campaigns)
    if ret_filter == "Kept (Not Returned)":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]
    if deliv_filter == "On-Time Only":
        mask &= ~df["Is_Late_Delivery"]
    elif deliv_filter == "Late Only":
        mask &= df["Is_Late_Delivery"]

    filtered = df.loc[mask].copy()
    st.sidebar.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** orders")
    return filtered


def _render_financial_definitions(quality_report: dict[str, Any]) -> None:
    with st.expander("📘 Financial Definitions, Reconciliation & Data Quality", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                **Financial Definitions & Reconciliation Logic**
                - **Gross Sales (INR)** = `Units × List_Price_INR` (`Gross_Sales_INR`)
                - **Discounts (INR)** = `Gross_Sales_INR − Net_Sales_INR`
                - **Net Sales (Pre-Return, INR)** = `Net_Sales_INR` (booked order value after promo discounts)
                - **Refunded Net Sales (INR)** = `Net_Sales_INR` on orders where `Returned = Yes`
                - **Realized Net Revenue (INR)** = `Net_Sales_INR` on orders where `Returned = No` (`0` on returned orders)
                - **COGS (INR)** = `Units × Unit_Cost_INR` (per historical dataset accounting, full COGS is written off on returned orders)
                - **Contribution Profit (INR)** = `Realized Net Revenue − COGS − Delivery Cost − Return Handling Cost`
                - **Primary Profit Margin (% of Net Sales)** = `Contribution Profit / Net Sales (Pre-Return) × 100`
                - **Realized Profit Margin (% of Realized Revenue)** = `Contribution Profit / Realized Net Revenue × 100`
                """
            )
        with c2:
            city_notes = quality_report.get("city_synonym_details", {})
            city_msg = (
                ", ".join(f"{k} ({v:,} rows)" for k, v in city_notes.items())
                if city_notes
                else "None needed"
            )
            st.markdown(
                f"""
                **Uploaded Dataset Quality & Cleaning Report**
                - **Valid Orders Loaded:** `{quality_report['clean_rows']:,}` of `{quality_report['initial_rows']:,}` rows (`{quality_report['date_min']}` to `{quality_report['date_max']}`)
                - **Exact Duplicate Rows Removed:** `{quality_report['exact_duplicates_removed']:,}` | **Duplicate Order IDs:** `{quality_report['duplicate_order_ids']:,}`
                - **City Synonym Standardization:** `{quality_report['city_standardized_count']:,}` rows ({city_msg})
                - **Missing Customer Ratings:** `{quality_report['missing_ratings_count']:,}` (`{quality_report['missing_ratings_pct']:.1f}%`; excluded from rating averages, not imputed)
                - **Accounting Identity Reconciliation:** Max row discrepancy `₹{quality_report['max_reconciliation_diff_inr']:.6f}` (`{quality_report['reconciliation_mismatch_rows']}` rows > ₹1)
                - **Discount Rounding Spread:** Max `|Discount_Pct − Implied Discount|` = `{quality_report['max_discount_rounding_diff_pp']:.3f} pp`
                """
            )


def _render_overview_tab(df: pd.DataFrame) -> None:
    kpis = compute_kpis(df)

    # Row 1 KPIs
    r1 = st.columns(4)
    r1[0].metric(
        "Gross Sales",
        _fmt_inr_compact(kpis["gross_sales"]),
        delta=f"{kpis['orders']:,} orders | {kpis['units']:,} units",
        delta_color="off",
    )
    r1[1].metric(
        "Net Sales (Pre-Return)",
        _fmt_inr_compact(kpis["net_sales"]),
        delta=f"Avg discount {kpis['avg_discount_pct']:.1f}% (-{_fmt_inr_compact(kpis['discounts'])})",
        delta_color="off",
    )
    r1[2].metric(
        "Contribution Profit",
        _fmt_inr_compact(kpis["contribution_profit"]),
        delta=f"{kpis['margin_net_pct']:.2f}% of Net Sales",
        delta_color="normal" if kpis["contribution_profit"] >= 0 else "inverse",
    )
    realized_margin_str = (
        f"{kpis['margin_realized_pct']:.2f}%"
        if not np.isnan(kpis["margin_realized_pct"])
        else "N/A"
    )
    r1[3].metric(
        "Realized Net Revenue",
        _fmt_inr_compact(kpis["realized_revenue"]),
        delta=f"Realized Margin: {realized_margin_str}",
        delta_color="off",
    )

    # Row 2 KPIs
    r2 = st.columns(4)
    r2[0].metric(
        "Return Rate",
        f"{kpis['return_rate_pct']:.2f}%",
        delta=f"{kpis['returned_orders']:,} returned (-{_fmt_inr_compact(kpis['refunded_sales'])} rev)",
        delta_color="off",
    )
    r2[1].metric(
        "Unprofitable Orders",
        f"{kpis['loss_orders_pct']:.1f}%",
        delta=f"{kpis['loss_orders']:,} loss-making orders",
        delta_color="off",
    )
    r2[2].metric(
        "On-Time Delivery Rate",
        f"{kpis['on_time_delivery_pct']:.1f}%",
        delta=f"{kpis['late_delivery_pct']:.1f}% late vs promised SLA",
        delta_color="off",
    )
    rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if not np.isnan(kpis["avg_rating"]) else "N/A"
    r2[3].metric(
        "Avg Customer Rating",
        rating_str,
        delta=f"Rated on {kpis['rating_coverage_pct']:.1f}% of orders",
        delta_color="off",
    )

    st.markdown("---")
    c_left, c_right = st.columns([1.15, 1.0])

    with c_left:
        st.subheader("Financial Reconciliation Waterfall (INR)")
        wf_df = compute_waterfall_data(kpis)
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=wf_df["Measure"].tolist(),
                x=wf_df["Stage"].tolist(),
                y=wf_df["Amount_INR"].tolist(),
                text=[_fmt_inr_compact(v) for v in wf_df["Amount_INR"]],
                textposition="outside",
                connector={"line": {"color": "rgba(128,128,128,0.4)"}},
                decreasing={"marker": {"color": "#E15759"}},
                increasing={"marker": {"color": "#59A14F"}},
                totals={"marker": {"color": "#4E79A7"}},
            )
        )
        fig_wf.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=40),
            yaxis_title="Amount (INR)",
            xaxis_tickangle=-25,
            showlegend=False,
        )
        st.plotly_chart(fig_wf, width="stretch")

    with c_right:
        st.subheader("Daily Net Sales, Profit & Return Rate")
        daily = (
            df.groupby(df["Order_Date"].dt.date)
            .agg(
                Net_Sales=("Net_Sales_INR", "sum"),
                Profit=("Contribution_Profit_INR", "sum"),
                Return_Rate=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            )
            .reset_index()
            .rename(columns={"Order_Date": "Date"})
        )
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(
                x=daily["Date"],
                y=daily["Net_Sales"],
                name="Net Sales (INR)",
                marker_color="rgba(78, 121, 167, 0.45)",
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Profit"],
                name="Contribution Profit (INR)",
                mode="lines+markers",
                line=dict(color="#59A14F", width=2.5),
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Return_Rate"],
                name="Return Rate (%)",
                mode="lines",
                line=dict(color="#E15759", width=2, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_trend.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        fig_trend.update_yaxes(title_text="INR", secondary_y=False)
        fig_trend.update_yaxes(title_text="Return Rate (%)", secondary_y=True)
        st.plotly_chart(fig_trend, width="stretch")

    # Kept vs Returned split
    st.subheader("Kept vs. Returned Orders Profit Split")
    split_df = pd.DataFrame(
        [
            {
                "Status": "Kept Orders (Returned = No)",
                "Orders": kpis["orders"] - kpis["returned_orders"],
                "Net_Sales_INR": kpis["realized_revenue"],
                "Contribution_Profit_INR": kpis["kept_profit"],
            },
            {
                "Status": "Returned Orders (Returned = Yes)",
                "Orders": kpis["returned_orders"],
                "Net_Sales_INR": kpis["refunded_sales"],
                "Contribution_Profit_INR": kpis["returned_profit_impact"],
            },
        ]
    )
    st.dataframe(
        split_df.style.format(
            {
                "Orders": "{:,}",
                "Net_Sales_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_diagnostics_tab(df: pd.DataFrame) -> None:
    st.subheader("Segment Profitability Explorer")
    dim_label_map = {
        "Campaign": "Campaign",
        "Category": "Category",
        "Product": "Product",
        "Sales Channel": "Sales_Channel",
        "City": "City",
    }
    selected_label = st.selectbox(
        "Analyze Profitability By Dimension",
        options=list(dim_label_map.keys()),
        index=0,
    )
    dim_col = dim_label_map[selected_label]
    seg_df = compute_segment_summary(df, dim_col)

    c1, c2 = st.columns(2)
    with c1:
        colors = ["#E15759" if v < 0 else "#4E79A7" for v in seg_df["Contribution_Profit_INR"]]
        fig_bar = go.Figure(
            go.Bar(
                x=seg_df["Contribution_Profit_INR"],
                y=seg_df[dim_col].astype(str),
                orientation="h",
                marker_color=colors,
                text=[
                    f"{_fmt_inr_compact(p)} ({m:.1f}%)"
                    for p, m in zip(seg_df["Contribution_Profit_INR"], seg_df["Margin_Net_Pct"])
                ],
                textposition="auto",
            )
        )
        fig_bar.update_layout(
            title=f"Contribution Profit & Net Margin by {selected_label}",
            xaxis_title="Contribution Profit (INR)",
            height=max(360, 32 * len(seg_df) + 100),
            margin=dict(l=10, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        fig_scatter = px.scatter(
            seg_df,
            x="Net_Sales_INR",
            y="Margin_Net_Pct",
            size="Orders",
            color="Return_Rate_Pct",
            hover_name=dim_col,
            color_continuous_scale="RdYlGn_r",
            labels={
                "Net_Sales_INR": "Net Sales (INR)",
                "Margin_Net_Pct": "Contribution Margin (% of Net Sales)",
                "Return_Rate_Pct": "Return Rate (%)",
            },
            title=f"Scale vs. Margin & Return Rate ({selected_label})",
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_scatter.update_layout(
            height=max(360, 32 * len(seg_df) + 100),
            margin=dict(l=10, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_scatter, width="stretch")

    display_cols = [
        dim_col,
        "Orders",
        "Net_Sales_INR",
        "Realized_Revenue_INR",
        "Contribution_Profit_INR",
        "Margin_Net_Pct",
        "Margin_Realized_Pct",
        "Return_Rate_Pct",
        "Late_Delivery_Pct",
        "Avg_Discount_Pct",
        "Loss_Orders_Pct",
        "Avg_Rating",
    ]
    st.dataframe(
        seg_df[display_cols].sort_values("Contribution_Profit_INR").style.format(
            {
                "Orders": "{:,}",
                "Net_Sales_INR": "₹{:,.0f}",
                "Realized_Revenue_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Margin_Net_Pct": "{:.2f}%",
                "Margin_Realized_Pct": "{:.2f}%",
                "Return_Rate_Pct": "{:.2f}%",
                "Late_Delivery_Pct": "{:.1f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Loss_Orders_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            },
            na_rep="N/A",
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Discount Depth vs. Profitability & Return Rate")
    disc_df = compute_discount_band_summary(df)
    if not disc_df.empty:
        fig_disc = make_subplots(specs=[[{"secondary_y": True}]])
        fig_disc.add_trace(
            go.Bar(
                x=disc_df["Discount_Band"].astype(str),
                y=disc_df["Contribution_Profit_INR"],
                name="Contribution Profit (INR)",
                marker_color=[
                    "#E15759" if v < 0 else "#4E79A7" for v in disc_df["Contribution_Profit_INR"]
                ],
            ),
            secondary_y=False,
        )
        fig_disc.add_trace(
            go.Scatter(
                x=disc_df["Discount_Band"].astype(str),
                y=disc_df["Margin_Net_Pct"],
                name="Margin (% Net Sales)",
                mode="lines+markers",
                line=dict(color="#59A14F", width=2.5),
            ),
            secondary_y=True,
        )
        fig_disc.add_trace(
            go.Scatter(
                x=disc_df["Discount_Band"].astype(str),
                y=disc_df["Return_Rate_Pct"],
                name="Return Rate (%)",
                mode="lines+markers",
                line=dict(color="#F28E2B", width=2.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_disc.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        fig_disc.update_yaxes(title_text="Contribution Profit (INR)", secondary_y=False)
        fig_disc.update_yaxes(title_text="Percentage (%)", secondary_y=True)
        st.plotly_chart(fig_disc, width="stretch")

    st.markdown("---")
    c_ret, c_del = st.columns(2)
    with c_ret:
        st.subheader("Return Reason Profit Impact")
        ret_df = compute_return_reason_summary(df)
        if ret_df.empty:
            st.info("No returned orders in the current filtered segment.")
        else:
            fig_ret = px.bar(
                ret_df,
                x="Profit_Impact_INR",
                y="Return_Reason",
                orientation="h",
                color="Late_Delivery_Pct",
                color_continuous_scale="OrRd",
                text=[
                    f"{int(n):,} orders ({_fmt_inr_compact(p)})"
                    for n, p in zip(ret_df["Returned_Orders"], ret_df["Profit_Impact_INR"])
                ],
                labels={
                    "Profit_Impact_INR": "Direct Profit Loss (INR)",
                    "Return_Reason": "Return Reason",
                    "Late_Delivery_Pct": "Late Delivery (%)",
                },
            )
            fig_ret.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_ret, width="stretch")

    with c_del:
        st.subheader("Delivery SLA vs. Margin, Returns & Ratings")
        deliv_df = compute_delivery_performance_summary(df)
        if not deliv_df.empty:
            st.dataframe(
                deliv_df[
                    [
                        "Delivery_Status",
                        "Orders",
                        "Contribution_Profit_INR",
                        "Margin_Net_Pct",
                        "Return_Rate_Pct",
                        "Avg_Discount_Pct",
                        "Avg_Rating",
                    ]
                ].style.format(
                    {
                        "Orders": "{:,}",
                        "Contribution_Profit_INR": "₹{:,.0f}",
                        "Margin_Net_Pct": "{:.2f}%",
                        "Return_Rate_Pct": "{:.2f}%",
                        "Avg_Discount_Pct": "{:.1f}%",
                        "Avg_Rating": "{:.2f}",
                    },
                    na_rep="N/A",
                ),
                width="stretch",
                hide_index=True,
            )

            # Delay bucket breakdown
            temp = df.copy()
            temp["Delay_Bucket"] = pd.cut(
                temp["Delivery_Delay_Hours"],
                bins=[-0.01, 0.0, 6.0, 12.0, 1e6],
                labels=["On Time (<=0h)", "0-6h Late", "6-12h Late", ">12h Late"],
            )
            delay_b = compute_segment_summary(temp, "Delay_Bucket")
            order_map = {"On Time (<=0h)": 0, "0-6h Late": 1, "6-12h Late": 2, ">12h Late": 3}
            delay_b["_ord"] = delay_b["Delay_Bucket"].astype(str).map(order_map)
            delay_b = delay_b.sort_values("_ord").drop(columns=["_ord"])
            fig_del = px.bar(
                delay_b,
                x="Delay_Bucket",
                y=["Margin_Net_Pct", "Return_Rate_Pct"],
                barmode="group",
                labels={"value": "Rate (%)", "Delay_Bucket": "Delivery Timeliness"},
                title="Margin & Return Rate by Delivery Delay",
            )
            fig_del.update_layout(height=250, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_del, width="stretch")


def _render_insights_tab(df: pd.DataFrame) -> None:
    st.header("Management Insights")
    st.caption(
        "All insights below are computed dynamically from the currently active dataset/filter selection. "
        "Historical segment comparisons show observed associations, not proven causal effects."
    )

    insights = generate_management_insights(df)
    for item in insights:
        sev = item["severity"]
        msg = f"**{item['title']}** — {item['detail']}"
        if sev == "critical":
            st.error(msg)
        elif sev == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    st.markdown("---")
    st.subheader("Prioritized Intervention Matrix")
    st.caption(
        "Candidate intervention areas ranked by cumulative negative-order drag / return loss within the active selection."
    )
    prio_df = rank_intervention_priorities(df)
    if prio_df.empty:
        st.info("No intervention priorities found for the current selection.")
    else:
        st.dataframe(
            prio_df.style.format(
                {
                    "Orders": "{:,}",
                    "Segment_Profit_INR": "₹{:,.0f}",
                    "Loss_Order_Drag_INR": "₹{:,.0f}",
                    "Segment_Margin_Pct": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def _render_whatif_tab(df: pd.DataFrame) -> None:
    st.subheader("Counterfactual What-If & Goal-Seeking Analysis")
    st.info(
        "**Model Assumptions & Interpretation Guide:** Historical associations (such as late deliveries or high discounts "
        "co-occurring with higher returns) do **not** establish causality. Scenario projections below are hypothetical estimates "
        "computed at the order level—not guaranteed outcomes. Discounts, optional demand elasticity, return reductions, cost "
        "efficiencies, and return salvage interact multiplicatively per order to avoid double-counting benefits."
    )

    # Scope selection
    c_scope1, c_scope2, c_reset = st.columns([1.2, 2.0, 0.8])
    with c_scope1:
        scope_dim = st.selectbox(
            "Target Scope Dimension",
            options=["All", "Campaign", "Category", "Sales_Channel", "City"],
            key="scn_scope_dim",
        )
    with c_scope2:
        if scope_dim == "All":
            scope_vals: list[str] = []
            st.text_input("Selected Scope Values", value="All Filtered Orders", disabled=True)
        else:
            options = sorted(df[scope_dim].astype(str).unique().tolist())
            scope_vals = st.multiselect(
                f"Select {scope_dim} Value(s)",
                options=options,
                key="scn_scope_vals",
                placeholder=f"Select {scope_dim}...",
            )
    with c_reset:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Reset to Baseline", key="btn_reset_scn", width="stretch"):
            _reset_scenario_controls()
            st.rerun()

    st.markdown("#### Decision Variables (Scenario Levers)")
    l1, l2, l3, l4 = st.columns(4)
    with l1:
        disc_cap = st.slider(
            "Max Discount Cap (%)",
            min_value=10.0,
            max_value=100.0,
            step=1.0,
            key="scn_disc_cap",
            help="Caps any scoped order discount above this percentage down to the cap (100% = no cap).",
        )
        disc_shift = st.slider(
            "General Discount Shift (pp)",
            min_value=-15.0,
            max_value=10.0,
            step=0.5,
            key="scn_disc_shift",
            help="Uniform percentage-point shift applied after any cap (negative = lower discounts).",
        )
    with l2:
        elasticity = st.slider(
            "Demand Volume Elasticity (% / 10pp cut)",
            min_value=-0.40,
            max_value=0.0,
            step=0.05,
            key="scn_elasticity",
            help="Assumed order volume change per 10 percentage-point discount reduction (0 = fixed volume).",
        )
        ret_red = st.slider(
            "Return Rate Reduction (%)",
            min_value=0.0,
            max_value=75.0,
            step=1.0,
            key="scn_ret_red",
            help="Relative reduction in return incidence (e.g., 25% cuts a 12% return rate to 9%).",
        )
    with l3:
        cogs_chg = st.slider(
            "Unit Cost (COGS) Change (%)",
            min_value=-20.0,
            max_value=15.0,
            step=0.5,
            key="scn_cogs_chg",
            help="Percentage change in unit product cost (negative = cost reduction).",
        )
        deliv_chg = st.slider(
            "Delivery Cost Change (%)",
            min_value=-30.0,
            max_value=15.0,
            step=1.0,
            key="scn_deliv_chg",
            help="Percentage change in outbound delivery expense.",
        )
    with l4:
        ret_hand_chg = st.slider(
            "Return Handling Cost Change (%)",
            min_value=-40.0,
            max_value=15.0,
            step=1.0,
            key="scn_ret_hand_chg",
            help="Percentage change in handling cost per returned order.",
        )
        salvage = st.slider(
            "Returned COGS Recovery (%)",
            min_value=0.0,
            max_value=70.0,
            step=1.0,
            key="scn_salvage",
            help="Share of returned item COGS recovered via restocking/resale (historical baseline = 0%).",
        )

    effective_scope_vals = tuple(scope_vals) if scope_dim != "All" else ()
    if scope_dim != "All" and not effective_scope_vals:
        st.info(f"Select one or more `{scope_dim}` values above to apply targeted levers, or switch scope to `All`.")

    cfg = ScenarioConfig(
        scope_dimension=scope_dim if (scope_dim == "All" or effective_scope_vals) else "All",
        scope_values=effective_scope_vals,
        discount_cap_pct=float(disc_cap),
        discount_shift_pp=float(disc_shift),
        demand_elasticity_per_10pp=float(elasticity),
        return_reduction_pct=float(ret_red),
        cogs_change_pct=float(cogs_chg),
        delivery_cost_change_pct=float(deliv_chg),
        return_handling_change_pct=float(ret_hand_chg),
        return_salvage_pct=float(salvage),
    )

    sim_res = simulate_scenario(df, cfg)
    base_k = sim_res["baseline_kpis"]
    sim_k = sim_res["kpis"]
    delta_k = sim_res["delta"]

    is_baseline_unchanged = (
        abs(delta_k["profit_inr"]) < 1e-6
        and abs(delta_k["net_sales_inr"]) < 1e-6
        and abs(delta_k["return_rate_pp"]) < 1e-6
    )
    if is_baseline_unchanged:
        st.success(
            "Baseline Verification: With no active changes, the scenario reproduces the historical baseline identically."
        )

    st.markdown("#### Actual Historical Baseline vs. Hypothetical Scenario")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Scenario Net Sales",
        _fmt_inr_compact(sim_k["net_sales"]),
        delta=f"{_fmt_inr(delta_k['net_sales_inr'])} vs baseline",
    )
    m2.metric(
        "Scenario Contribution Profit",
        _fmt_inr_compact(sim_k["contribution_profit"]),
        delta=f"{_fmt_inr(delta_k['profit_inr'])} vs baseline",
    )
    m3.metric(
        "Scenario Margin (% Net Sales)",
        f"{sim_k['margin_net_pct']:.2f}%",
        delta=f"{delta_k['margin_net_pp']:+.2f} pp vs baseline",
    )
    m4.metric(
        "Scenario Return Rate",
        f"{sim_k['return_rate_pct']:.2f}%",
        delta=f"{delta_k['return_rate_pp']:+.2f} pp vs baseline",
        delta_color="inverse",
    )

    comp_rows = [
        ("Expected Orders", f"{base_k['orders']:,.0f}", f"{sim_k['orders']:,.1f}", f"{sim_k['orders'] - base_k['orders']:+,.1f}"),
        ("Net Sales (Pre-Return)", _fmt_inr(base_k["net_sales"]), _fmt_inr(sim_k["net_sales"]), _fmt_inr(delta_k["net_sales_inr"])),
        ("Realized Net Revenue", _fmt_inr(base_k["realized_revenue"]), _fmt_inr(sim_k["realized_revenue"]), _fmt_inr(delta_k["realized_revenue_inr"])),
        ("Product Cost (COGS, net of salvage)", _fmt_inr(base_k["cogs"]), _fmt_inr(sim_k["cogs"]), _fmt_inr(sim_k["cogs"] - base_k["cogs"])),
        ("Delivery + Return Handling Cost", _fmt_inr(base_k["delivery_cost"] + base_k["return_handling_cost"]), _fmt_inr(sim_k["delivery_cost"] + sim_k["return_handling_cost"]), _fmt_inr((sim_k["delivery_cost"] + sim_k["return_handling_cost"]) - (base_k["delivery_cost"] + base_k["return_handling_cost"]))),
        ("Contribution Profit", _fmt_inr(base_k["contribution_profit"]), _fmt_inr(sim_k["contribution_profit"]), _fmt_inr(delta_k["profit_inr"])),
        ("Contribution Margin (% Net Sales)", f"{base_k['margin_net_pct']:.2f}%", f"{sim_k['margin_net_pct']:.2f}%", f"{delta_k['margin_net_pp']:+.2f} pp"),
        ("Contribution Margin (% Realized Rev)", f"{base_k['margin_realized_pct']:.2f}%", f"{sim_k['margin_realized_pct']:.2f}%", f"{delta_k['margin_realized_pp']:+.2f} pp"),
    ]
    comp_df = pd.DataFrame(comp_rows, columns=["Metric", "Actual Historical Baseline", "Hypothetical Scenario", "Estimated Change"])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("One-at-a-Time Sensitivity Analysis")
    st.caption("Standalone profit and margin change when varying one lever at a time within the selected scope.")
    sens_df = compute_sensitivity_tornado(
        df,
        scope_dimension=cfg.scope_dimension,
        scope_values=cfg.scope_values,
        demand_elasticity_per_10pp=float(elasticity),
    )
    if not sens_df.empty:
        c_s1, c_s2 = st.columns([1.1, 1.0])
        with c_s1:
            fig_sens = go.Figure(
                go.Bar(
                    x=sens_df["Profit_Change_INR"],
                    y=sens_df["Lever"],
                    orientation="h",
                    marker_color=["#59A14F" if x >= 0 else "#E15759" for x in sens_df["Profit_Change_INR"]],
                    text=[f"{_fmt_inr_compact(x)} ({m:+.2f} pp)" for x, m in zip(sens_df["Profit_Change_INR"], sens_df["Margin_Change_pp"])],
                    textposition="auto",
                )
            )
            fig_sens.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=20, b=20),
                xaxis_title="Estimated Profit Change (INR)",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_sens, width="stretch")
        with c_s2:
            st.dataframe(
                sens_df[["Lever", "Profit_Change_INR", "Margin_Change_pp", "New_Margin_Net_Pct", "Assumption"]].style.format(
                    {
                        "Profit_Change_INR": "₹{:,.0f}",
                        "Margin_Change_pp": "{:+.2f} pp",
                        "New_Margin_Net_Pct": "{:.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")
    st.subheader("Goal-Seeking Planner")
    st.caption(
        "Specify a profitability target and feasible intervention limits. The solver searches for a balanced multi-lever plan "
        "(and single-lever alternatives where possible), or reports whether the target is unattainable within your limits."
    )

    g1, g2, g3 = st.columns([1.2, 1.0, 1.0])
    with g1:
        target_metric_label = st.selectbox(
            "Target Metric",
            options=[
                "Contribution Margin (% of Net Sales)",
                "Contribution Margin (% of Realized Revenue)",
                "Contribution Profit (INR)",
            ],
            key="goal_metric",
        )
    metric_code_map = {
        "Contribution Margin (% of Net Sales)": "margin_net_pct",
        "Contribution Margin (% of Realized Revenue)": "margin_realized_pct",
        "Contribution Profit (INR)": "profit_inr",
    }
    target_metric_code = metric_code_map[target_metric_label]

    with g2:
        if target_metric_code == "profit_inr":
            default_tgt = round(base_k["contribution_profit"] * 1.25, -3)
            target_val = st.number_input(
                "Target Value (INR)",
                value=float(default_tgt),
                step=100000.0,
                format="%.0f",
                key="goal_val_inr",
            )
        else:
            base_m = base_k["margin_net_pct"] if target_metric_code == "margin_net_pct" else base_k["margin_realized_pct"]
            default_m = round((0.0 if np.isnan(base_m) else base_m) + 5.0, 1)
            target_val = st.number_input(
                "Target Margin (%)",
                min_value=-100.0,
                max_value=95.0,
                value=float(min(95.0, default_m)),
                step=0.5,
                format="%.2f",
                key="goal_val_pct",
            )
    with g3:
        goal_elast = st.number_input(
            "Assumed Demand Elasticity (% / 10pp cut)",
            min_value=-0.50,
            max_value=0.0,
            value=float(elasticity),
            step=0.05,
            format="%.2f",
            key="goal_elast",
        )

    st.markdown("**Allowed Intervention Limits**")
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        allow_disc = st.checkbox("Discount Cap", value=True, key="goal_allow_disc")
        min_disc_cap = st.number_input("Min Cap (%)", min_value=10.0, max_value=95.0, value=25.0, step=1.0, disabled=not allow_disc, key="goal_min_cap")
    with b2:
        allow_ret = st.checkbox("Reduce Returns", value=True, key="goal_allow_ret")
        max_ret_red = st.number_input("Max Cut (%)", min_value=1.0, max_value=75.0, value=40.0, step=1.0, disabled=not allow_ret, key="goal_max_ret")
    with b3:
        allow_cogs = st.checkbox("Cut Unit Cost", value=True, key="goal_allow_cogs")
        max_cogs_red = st.number_input("Max Cut (%)", min_value=1.0, max_value=25.0, value=8.0, step=0.5, disabled=not allow_cogs, key="goal_max_cogs")
    with b4:
        allow_deliv = st.checkbox("Cut Delivery Cost", value=True, key="goal_allow_deliv")
        max_deliv_red = st.number_input("Max Cut (%)", min_value=1.0, max_value=35.0, value=15.0, step=1.0, disabled=not allow_deliv, key="goal_max_deliv")
    with b5:
        allow_salvage = st.checkbox("Return Salvage", value=False, key="goal_allow_salv")
        max_salvage = st.number_input("Max Recovery (%)", min_value=1.0, max_value=70.0, value=30.0, step=1.0, disabled=not allow_salvage, key="goal_max_salv")

    if st.button("Solve for Target", type="primary", key="btn_goal_seek"):
        if np.isnan(target_val) or np.isinf(target_val):
            st.error("Please enter a valid finite target value.")
        elif target_metric_code == "margin_realized_pct" and np.isnan(base_k["margin_realized_pct"]):
            st.error("Realized Net Revenue is ₹0 in the current selection, so Realized Revenue Margin is undefined.")
        else:
            goal_cfg = GoalSeekConfig(
                target_metric=target_metric_code,
                target_value=float(target_val),
                allow_discount_cap=bool(allow_disc),
                min_discount_cap_pct=float(min_disc_cap),
                allow_return_reduction=bool(allow_ret),
                max_return_reduction_pct=float(max_ret_red),
                allow_cogs_reduction=bool(allow_cogs),
                max_cogs_reduction_pct=float(max_cogs_red),
                allow_delivery_reduction=bool(allow_deliv),
                max_delivery_reduction_pct=float(max_deliv_red),
                allow_return_salvage=bool(allow_salvage),
                max_return_salvage_pct=float(max_salvage),
                demand_elasticity_per_10pp=float(goal_elast),
                scope_dimension=cfg.scope_dimension,
                scope_values=cfg.scope_values,
            )
            st.session_state["goal_last_output"] = solve_goal_seek(df, goal_cfg)
            st.session_state["goal_last_metric_code"] = target_metric_code

    goal_out = st.session_state.get("goal_last_output")
    if goal_out:
        status = goal_out["status"]
        m_code = st.session_state.get("goal_last_metric_code", "margin_net_pct")
        fmt_val = _fmt_inr if m_code == "profit_inr" else (lambda v: f"{v:.2f}%")

        if status == "already_achieved":
            st.success(
                f"**Target Already Achieved:** Baseline is `{fmt_val(goal_out['baseline_value'])}` "
                f"vs target `{fmt_val(goal_out['target_value'])}`."
            )
        elif status == "proven_unattainable":
            st.error(
                f"**Proven Unattainable Within Limits:** {goal_out['message']} "
                f"Maximum achievable value within configured bounds is `{fmt_val(goal_out['max_achievable_value'])}` "
                f"(target: `{fmt_val(goal_out['target_value'])}`)."
            )
        elif status == "search_not_found":
            st.warning(
                f"**Search Did Not Find a Solution:** {goal_out['message']} "
                f"Best value found during grid/bisection search was `{fmt_val(goal_out['max_achievable_value'])}` "
                f"(target: `{fmt_val(goal_out['target_value'])}`). Try relaxing limits or reducing demand elasticity."
            )
        elif status == "solution_found":
            sol_cfg: ScenarioConfig = goal_out["best_config"]
            sol_k = goal_out["result"]["kpis"]
            st.success(
                f"**Feasible Balanced Plan Found:** Achieves `{fmt_val(sol_k['contribution_profit'] if m_code == 'profit_inr' else sol_k[m_code])}` "
                f"(Contribution Profit: `{_fmt_inr(sol_k['contribution_profit'])}`, "
                f"Net Sales Margin: `{sol_k['margin_net_pct']:.2f}%`)."
            )
            plan_rows = [
                ("Discount Cap (%)", f"{sol_cfg.discount_cap_pct:.1f}%" if sol_cfg.discount_cap_pct < 99.95 else "No cap (100%)"),
                ("Return Rate Reduction (%)", f"{sol_cfg.return_reduction_pct:.1f}%"),
                ("Unit Cost (COGS) Change (%)", f"{sol_cfg.cogs_change_pct:+.2f}%"),
                ("Delivery Cost Change (%)", f"{sol_cfg.delivery_cost_change_pct:+.1f}%"),
                ("Returned COGS Salvage (%)", f"{sol_cfg.return_salvage_pct:.1f}%"),
            ]
            st.dataframe(pd.DataFrame(plan_rows, columns=["Decision Lever", "Required Setting"]), width="stretch", hide_index=True)

            single_opts = goal_out.get("single_lever_options", [])
            if single_opts:
                st.markdown("**Single-Lever Alternatives (Within Individual Bounds)**")
                s_rows = []
                for opt in single_opts:
                    c: ScenarioConfig = opt["config"]
                    rk = opt["result"]["kpis"]
                    if "Discount" in opt["lever"]:
                        setting = f"Cap discounts at {c.discount_cap_pct:.1f}%"
                    elif "Return Rate" in opt["lever"]:
                        setting = f"Reduce returns by {c.return_reduction_pct:.1f}%"
                    elif "COGS" in opt["lever"]:
                        setting = f"Reduce unit cost by {abs(c.cogs_change_pct):.2f}%"
                    elif "Delivery" in opt["lever"]:
                        setting = f"Reduce delivery cost by {abs(c.delivery_cost_change_pct):.1f}%"
                    else:
                        setting = f"Recover {c.return_salvage_pct:.1f}% of returned COGS"
                    s_rows.append(
                        {
                            "Single Lever": opt["lever"],
                            "Required Change": setting,
                            "Resulting Profit (INR)": _fmt_inr(rk["contribution_profit"]),
                            "Resulting Margin (% Net Sales)": f"{rk['margin_net_pct']:.2f}%",
                        }
                    )
                st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)
            else:
                st.caption("No single lever alone can reach this target within its individual limit; a multi-lever combination is required.")


def main() -> None:
    st.sidebar.title("Profitability Copilot")
    st.sidebar.caption(
        "Privacy notice: Do not upload confidential or personal data. Files stay in memory for this session only."
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload Orders CSV",
        type=["csv"],
        help="Upload any compatible e-commerce orders CSV file regardless of filename.",
    )
    _sync_uploaded_file(uploaded_file)

    if st.session_state.get("upload_error"):
        st.error(f"**Invalid Upload:** {st.session_state['upload_error']}")
        _render_landing_instructions()
        return

    df: pd.DataFrame | None = st.session_state.get("dataset_df")
    quality_report: dict[str, Any] | None = st.session_state.get("quality_report")
    if df is None or quality_report is None:
        _render_landing_instructions()
        return

    st.title("📊 E-Commerce Profitability Decision-Support Dashboard")
    st.caption(
        f"Active dataset: `{st.session_state.get('dataset_name', 'Uploaded CSV')}` "
        f"| Session-only in-memory processing | Public classroom notice: do not upload confidential or personal data."
    )

    filtered_df = _render_sidebar_filters(df)
    _render_financial_definitions(quality_report)

    if filtered_df.empty:
        st.warning(
            "No orders match the current sidebar filter combination. "
            "Please broaden your filters or click **Reset** in the sidebar."
        )
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "Profitability Diagnostics",
            "Management Insights",
            "What-If & Goal Seeking",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df)
    with tab2:
        _render_diagnostics_tab(filtered_df)
    with tab3:
        _render_insights_tab(filtered_df)
    with tab4:
        _render_whatif_tab(filtered_df)


if __name__ == "__main__":
    main()
