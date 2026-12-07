"""Core data validation, cleaning, diagnostic analytics, what-if simulation,
and goal-seeking engine for the E-Commerce Profitability Decision Support App.

All calculations run purely in memory on the session's uploaded DataFrame.
No uploaded data is ever cached globally, written to disk, or logged.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Contribution_Profit_INR",
]

OPTIONAL_COLUMNS: list[str] = [
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
]

NUMERIC_REQUIRED_COLUMNS: list[str] = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
]

STRING_REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Returned",
]

CITY_SYNONYMS: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails structural or content validation."""


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters controlling a counterfactual management scenario."""

    scope_dimension: str = "All"  # "All", "Category", "Campaign", "Sales_Channel", "City"
    scope_values: tuple[str, ...] = ()
    discount_cap_pct: float = 100.0
    discount_shift_pp: float = 0.0
    demand_elasticity_per_10pp: float = 0.0  # <= 0, e.g. -0.10 means -10% volume per +10pp discount cut
    return_reduction_pct: float = 0.0  # relative reduction in returns, 0..80
    cogs_change_pct: float = 0.0  # e.g. -5.0 means 5% reduction in unit cost
    delivery_cost_change_pct: float = 0.0  # e.g. -10.0 means 10% reduction in delivery cost
    return_handling_change_pct: float = 0.0  # e.g. -15.0 means 15% reduction in return handling cost
    return_salvage_pct: float = 0.0  # % of returned COGS recovered/restocked (0..80)


@dataclass(frozen=True)
class GoalSeekConfig:
    """Target and intervention bounds for management goal-seeking."""

    target_metric: str  # "profit_inr" or "margin_net_pct" or "margin_realized_pct"
    target_value: float
    allow_discount_cap: bool = True
    min_discount_cap_pct: float = 20.0
    allow_return_reduction: bool = True
    max_return_reduction_pct: float = 50.0
    allow_cogs_reduction: bool = True
    max_cogs_reduction_pct: float = 10.0
    allow_delivery_reduction: bool = True
    max_delivery_reduction_pct: float = 20.0
    allow_return_salvage: bool = False
    max_return_salvage_pct: float = 40.0
    demand_elasticity_per_10pp: float = 0.0
    scope_dimension: str = "All"
    scope_values: tuple[str, ...] = ()


def _decode_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes into a DataFrame using UTF-8 with safe fallback."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise DataValidationError("The uploaded file is empty. Please upload a non-empty CSV file.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError(
                "The uploaded CSV contains no columns or data rows."
            ) from exc
        except pd.errors.ParserError as exc:
            raise DataValidationError(
                f"Could not parse the file as a valid CSV ({exc}). Please check delimiters and quoting."
            ) from exc
    raise DataValidationError(f"Unable to decode file text encoding ({last_error}).")


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, and enrich an uploaded order CSV in memory.

    Returns the cleaned DataFrame and a structured data-quality summary dict.
    """
    raw_df = _decode_csv_bytes(file_bytes)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    if raw_df.empty:
        raise DataValidationError("The uploaded CSV has headers but 0 order rows.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = raw_df.copy()
    initial_rows = len(df)

    # Deduplicate exact full-row duplicates if present
    exact_dup_count = int(df.duplicated().sum())
    if exact_dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Clean string columns
    for col in STRING_REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        if col != "Returned":
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    missing_required_strings = int(df[STRING_REQUIRED_COLUMNS].isna().any(axis=1).sum())
    if missing_required_strings > 0:
        df = df.dropna(subset=STRING_REQUIRED_COLUMNS).reset_index(drop=True)

    # Standardize City synonyms (e.g., Bangalore -> Bengaluru)
    raw_cities = df["City"].astype(str)
    city_lower = raw_cities.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    mapped_cities = city_lower.map(CITY_SYNONYMS)
    city_standardized_mask = mapped_cities.notna() & (raw_cities != mapped_cities)
    city_standardized_count = int(city_standardized_mask.sum())
    city_synonym_details: dict[str, int] = {}
    if city_standardized_count > 0:
        for orig_val, cnt in raw_cities[city_standardized_mask].value_counts().items():
            city_synonym_details[f"{orig_val} -> {CITY_SYNONYMS[orig_val.lower().strip()]}"] = int(cnt)
    df["City"] = np.where(mapped_cities.notna(), mapped_cities, raw_cities)

    # Normalize Returned flag
    ret_norm = df["Returned"].astype(str).str.strip().str.lower()
    ret_map = {"yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes", "no": "No", "n": "No", "false": "No", "0": "No"}
    df["Returned"] = ret_norm.map(ret_map)
    invalid_returned_count = int(df["Returned"].isna().sum())
    if invalid_returned_count > 0:
        df = df.dropna(subset=["Returned"]).reset_index(drop=True)

    # Parse Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates_count = int(df["Order_Date"].isna().sum())
    if invalid_dates_count > 0:
        df = df.dropna(subset=["Order_Date"]).reset_index(drop=True)

    # Coerce required numeric columns
    invalid_numeric_rows = 0
    for col in NUMERIC_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad_num_mask = df[NUMERIC_REQUIRED_COLUMNS].isna().any(axis=1)
    invalid_numeric_rows = int(bad_num_mask.sum())
    if invalid_numeric_rows > 0:
        df = df.loc[~bad_num_mask].reset_index(drop=True)

    # Filter non-positive Units or List_Price_INR or Gross_Sales_INR
    invalid_domain_mask = (df["Units"] <= 0) | (df["List_Price_INR"] <= 0) | (df["Gross_Sales_INR"] <= 0)
    invalid_domain_rows = int(invalid_domain_mask.sum())
    if invalid_domain_rows > 0:
        df = df.loc[~invalid_domain_mask].reset_index(drop=True)

    if df.empty:
        raise DataValidationError(
            "No valid order rows remain after validating dates, numeric fields, and return status."
        )

    # Optional columns handling
    if "Order_Hour" in df.columns:
        df["Order_Hour"] = pd.to_numeric(df["Order_Hour"], errors="coerce")
    else:
        df["Order_Hour"] = np.nan

    if "Delivery_Distance_km" in df.columns:
        df["Delivery_Distance_km"] = pd.to_numeric(df["Delivery_Distance_km"], errors="coerce")
    else:
        df["Delivery_Distance_km"] = np.nan

    if "Customer_Rating" in df.columns:
        df["Customer_Rating"] = pd.to_numeric(df["Customer_Rating"], errors="coerce")
        out_of_range_ratings = int(((df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0)).sum())
        df.loc[(df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0), "Customer_Rating"] = np.nan
    else:
        out_of_range_ratings = 0
        df["Customer_Rating"] = np.nan

    missing_ratings_count = int(df["Customer_Rating"].isna().sum())

    if "Return_Reason" in df.columns:
        df["Return_Reason"] = df["Return_Reason"].astype("string").str.strip()
        df["Return_Reason"] = df["Return_Reason"].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    else:
        df["Return_Reason"] = pd.Series(pd.NA, index=df.index, dtype="string")

    is_ret = df["Returned"] == "Yes"
    missing_reason_on_returned = int((is_ret & df["Return_Reason"].isna()).sum())
    df.loc[~is_ret, "Return_Reason"] = "Not Returned"
    df.loc[is_ret & df["Return_Reason"].isna(), "Return_Reason"] = "Unspecified"

    # Duplicate Order_ID check
    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())

    # Derived financial & operational columns
    df["Is_Returned"] = is_ret
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Effective_Discount_Pct"] = np.clip(
        (1.0 - df["Net_Sales_INR"] / df["Gross_Sales_INR"]) * 100.0, 0.0, 100.0
    )
    df["Realized_Net_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Net_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Reconciled_Profit_INR"] = (
        df["Realized_Net_Revenue_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )

    reconciliation_diff = (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs()
    max_reconciliation_diff = float(reconciliation_diff.max())
    reconciliation_mismatch_rows = int((reconciliation_diff > 1.0).sum())
    disc_rounding_max_diff = float((df["Discount_Pct"] - df["Effective_Discount_Pct"]).abs().max())

    df["Is_Late_Delivery"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delivery_Delay_Hours"] = np.maximum(0.0, df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"])
    df["Is_Loss_Order"] = df["Contribution_Profit_INR"] < 0

    quality_report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "clean_rows": len(df),
        "columns_count": len(raw_df.columns),
        "exact_duplicates_removed": exact_dup_count,
        "duplicate_order_ids": duplicate_order_ids,
        "dropped_missing_required_strings": missing_required_strings,
        "dropped_invalid_returned": invalid_returned_count,
        "dropped_invalid_dates": invalid_dates_count,
        "dropped_invalid_numeric": invalid_numeric_rows,
        "dropped_invalid_domain": invalid_domain_rows,
        "city_standardized_count": city_standardized_count,
        "city_synonym_details": city_synonym_details,
        "missing_ratings_count": missing_ratings_count,
        "missing_ratings_pct": (missing_ratings_count / len(df) * 100.0) if len(df) else 0.0,
        "out_of_range_ratings_cleared": out_of_range_ratings,
        "missing_reason_on_returned": missing_reason_on_returned,
        "max_reconciliation_diff_inr": max_reconciliation_diff,
        "reconciliation_mismatch_rows": reconciliation_mismatch_rows,
        "max_discount_rounding_diff_pp": disc_rounding_max_diff,
        "date_min": df["Order_Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order_Date"].max().strftime("%Y-%m-%d"),
    }
    return df, quality_report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute core financial and operational KPIs for a DataFrame slice."""
    n = len(df)
    if n == 0:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discounts": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_net_pct": 0.0,
            "margin_realized_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "late_delivery_pct": 0.0,
            "on_time_delivery_pct": 0.0,
            "avg_discount_pct": 0.0,
            "avg_rating": float("nan"),
            "rating_coverage_pct": 0.0,
            "loss_orders": 0,
            "loss_orders_pct": 0.0,
            "returned_profit_impact": 0.0,
            "kept_profit": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    discounts = float(df["Discount_Amount_INR"].sum())
    refunded_sales = float(df["Refunded_Net_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Net_Revenue_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())

    returned_mask = df["Is_Returned"]
    returned_orders = int(returned_mask.sum())
    late_orders = int(df["Is_Late_Delivery"].sum())
    loss_orders = int(df["Is_Loss_Order"].sum())
    rating_valid = df["Customer_Rating"].dropna()

    return {
        "orders": int(n),
        "units": int(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discounts": discounts,
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": profit,
        "margin_net_pct": (profit / net_sales * 100.0) if net_sales > 0 else 0.0,
        "margin_realized_pct": (profit / realized_revenue * 100.0) if realized_revenue > 0 else float("nan"),
        "return_rate_pct": returned_orders / n * 100.0,
        "returned_orders": returned_orders,
        "late_delivery_pct": late_orders / n * 100.0,
        "on_time_delivery_pct": (n - late_orders) / n * 100.0,
        "avg_discount_pct": float(df["Effective_Discount_Pct"].mean()),
        "avg_rating": float(rating_valid.mean()) if len(rating_valid) > 0 else float("nan"),
        "rating_coverage_pct": len(rating_valid) / n * 100.0,
        "loss_orders": loss_orders,
        "loss_orders_pct": loss_orders / n * 100.0,
        "returned_profit_impact": float(df.loc[returned_mask, "Contribution_Profit_INR"].sum()),
        "kept_profit": float(df.loc[~returned_mask, "Contribution_Profit_INR"].sum()),
    }


def compute_waterfall_data(kpis: dict[str, float]) -> pd.DataFrame:
    """Return ordered rows for the financial reconciliation waterfall."""
    rows = [
        ("Gross Sales", kpis["gross_sales"], "absolute"),
        ("Discounts", -kpis["discounts"], "relative"),
        ("Net Sales (Pre-Return)", kpis["net_sales"], "total"),
        ("Refunded Sales (Returns)", -kpis["refunded_sales"], "relative"),
        ("Realized Net Revenue", kpis["realized_revenue"], "total"),
        ("Product Cost (COGS)", -kpis["cogs"], "relative"),
        ("Delivery Cost", -kpis["delivery_cost"], "relative"),
        ("Return Handling Cost", -kpis["return_handling_cost"], "relative"),
        ("Contribution Profit", kpis["contribution_profit"], "total"),
    ]
    return pd.DataFrame(rows, columns=["Stage", "Amount_INR", "Measure"])


def compute_segment_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate sales, costs, profitability, and operational metrics by a dimension."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, observed=True)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Net_Revenue_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late_Delivery", lambda s: float(s.mean() * 100.0)),
            Avg_Discount_Pct=("Effective_Discount_Pct", "mean"),
            Avg_Rating=("Customer_Rating", "mean"),
            Loss_Orders_Pct=("Is_Loss_Order", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
    )
    grouped["Margin_Net_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Margin_Realized_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        np.nan,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def compute_discount_band_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Group orders into standard discount bands to reveal margin cliffs."""
    if df.empty:
        return pd.DataFrame()

    bins = [-0.01, 10.0, 20.0, 30.0, 40.0, 100.0]
    labels = ["0-10%", "10-20%", "20-30%", "30-40%", ">40%"]
    temp = df.copy()
    temp["Discount_Band"] = pd.cut(temp["Effective_Discount_Pct"], bins=bins, labels=labels)
    summary = compute_segment_summary(temp, "Discount_Band")
    # Preserve natural band order
    order_map = {lbl: idx for idx, lbl in enumerate(labels)}
    summary["_ord"] = summary["Discount_Band"].astype(str).map(order_map)
    return summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def compute_return_reason_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Break down returned orders by return reason and financial profit drag."""
    ret = df[df["Is_Returned"]]
    if ret.empty:
        return pd.DataFrame()

    total_ret_orders = len(ret)
    total_ret_loss = float(ret["Contribution_Profit_INR"].sum())
    grouped = (
        ret.groupby("Return_Reason", observed=True)
        .agg(
            Returned_Orders=("Order_ID", "count"),
            Refunded_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Lost_COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Profit_Impact_INR=("Contribution_Profit_INR", "sum"),
            Late_Delivery_Pct=("Is_Late_Delivery", lambda s: float(s.mean() * 100.0)),
        )
        .reset_index()
    )
    grouped["Share_of_Returns_Pct"] = grouped["Returned_Orders"] / total_ret_orders * 100.0
    grouped["Share_of_Return_Loss_Pct"] = np.where(
        total_ret_loss < 0,
        grouped["Profit_Impact_INR"] / total_ret_loss * 100.0,
        0.0,
    )
    return grouped.sort_values("Profit_Impact_INR", ascending=True).reset_index(drop=True)


def compute_delivery_performance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare on-time vs late deliveries dynamically."""
    if df.empty:
        return pd.DataFrame()
    temp = df.copy()
    temp["Delivery_Status"] = np.where(temp["Is_Late_Delivery"], "Late Delivery", "On-Time Delivery")
    return compute_segment_summary(temp, "Delivery_Status")


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute data-driven managerial insights purely from the active DataFrame."""
    if df.empty:
        return []

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Overall Profitability & Loss-Making Order Concentration
    loss_df = df[df["Is_Loss_Order"]]
    loss_sum = float(loss_df["Contribution_Profit_INR"].sum()) if not loss_df.empty else 0.0
    insights.append(
        {
            "title": "Contribution Margin & Loss-Order Drag",
            "severity": "warning" if kpis["margin_net_pct"] < 18.0 else "info",
            "detail": (
                f"Across {kpis['orders']:,} orders, Net Sales (pre-return) total ₹{kpis['net_sales']:,.0f}, "
                f"yielding ₹{kpis['contribution_profit']:,.0f} in Contribution Profit "
                f"({kpis['margin_net_pct']:.2f}% of Net Sales; {kpis['margin_realized_pct']:.2f}% of Realized Revenue). "
                f"However, {kpis['loss_orders']:,} orders ({kpis['loss_orders_pct']:.1f}%) are unprofitable, "
                f"creating ₹{abs(loss_sum):,.0f} in cumulative negative contribution."
            ),
        }
    )

    # 2. Returns Impact
    if kpis["returned_orders"] > 0:
        top_reasons = compute_return_reason_summary(df)
        reason_text = ""
        if not top_reasons.empty:
            top_r = top_reasons.iloc[0]
            reason_text = (
                f" The largest return-loss driver is '{top_r['Return_Reason']}' "
                f"({int(top_r['Returned_Orders']):,} returns, ₹{abs(top_r['Profit_Impact_INR']):,.0f} direct profit loss)."
            )
        insights.append(
            {
                "title": "Return Erosion of Realized Profit",
                "severity": "critical" if kpis["return_rate_pct"] >= 10.0 else "info",
                "detail": (
                    f"{kpis['returned_orders']:,} returned orders ({kpis['return_rate_pct']:.2f}% return rate) "
                    f"erase ₹{kpis['refunded_sales']:,.0f} in booked Net Sales and generate "
                    f"₹{abs(kpis['returned_profit_impact']):,.0f} in direct net loss (unrecovered COGS, outbound delivery, "
                    f"and return handling), compared to +₹{kpis['kept_profit']:,.0f} earned on kept orders.{reason_text}"
                ),
            }
        )

    # 3. Campaign & Channel Performance Spread
    camp_df = compute_segment_summary(df, "Campaign")
    if len(camp_df) >= 2:
        worst_c = camp_df.iloc[0]
        best_c = camp_df.iloc[-1]
        insights.append(
            {
                "title": "Campaign Profitability Divergence",
                "severity": "critical" if worst_c["Contribution_Profit_INR"] < 0 else "warning",
                "detail": (
                    f"Campaign '{worst_c['Campaign']}' is the weakest performer with "
                    f"₹{worst_c['Contribution_Profit_INR']:,.0f} profit ({worst_c['Margin_Net_Pct']:.2f}% Net Sales margin, "
                    f"{worst_c['Avg_Discount_Pct']:.1f}% avg discount, {worst_c['Return_Rate_Pct']:.1f}% return rate), "
                    f"whereas '{best_c['Campaign']}' leads at ₹{best_c['Contribution_Profit_INR']:,.0f} "
                    f"({best_c['Margin_Net_Pct']:.2f}% margin)."
                ),
            }
        )

    # 4. Category & Product Extremes
    cat_df = compute_segment_summary(df, "Category")
    prod_df = compute_segment_summary(df, "Product")
    if len(cat_df) >= 1 and len(prod_df) >= 1:
        low_margin_cat = cat_df.sort_values("Margin_Net_Pct").iloc[0]
        high_margin_cat = cat_df.sort_values("Margin_Net_Pct").iloc[-1]
        low_margin_prod = prod_df.sort_values("Margin_Net_Pct").iloc[0]
        high_margin_prod = prod_df.sort_values("Margin_Net_Pct").iloc[-1]
        insights.append(
            {
                "title": "Category & Product Margin Spread",
                "severity": "warning",
                "detail": (
                    f"Category '{low_margin_cat['Category']}' has the lowest Net Sales margin at "
                    f"{low_margin_cat['Margin_Net_Pct']:.2f}% (return rate {low_margin_cat['Return_Rate_Pct']:.1f}%), "
                    f"versus '{high_margin_cat['Category']}' at {high_margin_cat['Margin_Net_Pct']:.2f}%. "
                    f"At the SKU level, '{low_margin_prod['Product']}' trails at {low_margin_prod['Margin_Net_Pct']:.2f}% margin "
                    f"while '{high_margin_prod['Product']}' reaches {high_margin_prod['Margin_Net_Pct']:.2f}%."
                ),
            }
        )

    # 5. Discount Cliff
    disc_df = compute_discount_band_summary(df)
    if not disc_df.empty:
        neg_bands = disc_df[disc_df["Contribution_Profit_INR"] < 0]
        low_band = disc_df.iloc[0]
        if not neg_bands.empty:
            worst_band = neg_bands.sort_values("Contribution_Profit_INR").iloc[0]
            insights.append(
                {
                    "title": "Deep-Discount Margin Cliff",
                    "severity": "critical",
                    "detail": (
                        f"Orders in the {worst_band['Discount_Band']} discount tier ({int(worst_band['Orders']):,} orders) "
                        f"produce a net loss of ₹{abs(worst_band['Contribution_Profit_INR']):,.0f} "
                        f"({worst_band['Margin_Net_Pct']:.2f}% margin, {worst_band['Return_Rate_Pct']:.1f}% return rate), "
                        f"compared to {low_band['Margin_Net_Pct']:.2f}% margin in the {low_band['Discount_Band']} tier."
                    ),
                }
            )
        else:
            worst_band = disc_df.sort_values("Margin_Net_Pct").iloc[0]
            insights.append(
                {
                    "title": "Discount Depth vs. Margin Compression",
                    "severity": "info",
                    "detail": (
                        f"Margin compresses from {low_band['Margin_Net_Pct']:.2f}% in the {low_band['Discount_Band']} tier "
                        f"to {worst_band['Margin_Net_Pct']:.2f}% in the {worst_band['Discount_Band']} tier."
                    ),
                }
            )

    # 6. Channel & City Differences
    chan_df = compute_segment_summary(df, "Sales_Channel")
    city_df = compute_segment_summary(df, "City")
    if len(chan_df) >= 2 and len(city_df) >= 2:
        worst_ch = chan_df.sort_values("Margin_Net_Pct").iloc[0]
        best_ch = chan_df.sort_values("Margin_Net_Pct").iloc[-1]
        worst_city = city_df.sort_values("Margin_Net_Pct").iloc[0]
        best_city = city_df.sort_values("Margin_Net_Pct").iloc[-1]
        insights.append(
            {
                "title": "Channel & Geographic Margin Gaps",
                "severity": "info",
                "detail": (
                    f"Channel '{worst_ch['Sales_Channel']}' trails at {worst_ch['Margin_Net_Pct']:.2f}% Net Sales margin "
                    f"({worst_ch['Return_Rate_Pct']:.1f}% return rate) compared to '{best_ch['Sales_Channel']}' "
                    f"at {best_ch['Margin_Net_Pct']:.2f}%. Across cities, '{worst_city['City']}' has the tightest margin "
                    f"({worst_city['Margin_Net_Pct']:.2f}%) vs '{best_city['City']}' ({best_city['Margin_Net_Pct']:.2f}%)."
                ),
            }
        )

    # 7. Delivery SLA Association (carefully phrased as observed association, not causation)
    deliv_df = compute_delivery_performance_summary(df)
    if len(deliv_df) == 2:
        late_row = deliv_df[deliv_df["Delivery_Status"] == "Late Delivery"].iloc[0]
        ontime_row = deliv_df[deliv_df["Delivery_Status"] == "On-Time Delivery"].iloc[0]
        insights.append(
            {
                "title": "Delivery SLA Bottleneck & Associated Outcomes",
                "severity": "warning" if kpis["late_delivery_pct"] > 30.0 else "info",
                "detail": (
                    f"{kpis['late_delivery_pct']:.1f}% of orders missed promised delivery hours. "
                    f"In historical data, late orders are associated with lower margin "
                    f"({late_row['Margin_Net_Pct']:.2f}% vs {ontime_row['Margin_Net_Pct']:.2f}% on-time), "
                    f"higher return rates ({late_row['Return_Rate_Pct']:.1f}% vs {ontime_row['Return_Rate_Pct']:.1f}%), "
                    f"and lower ratings ({late_row['Avg_Rating']:.2f} vs {ontime_row['Avg_Rating']:.2f}); "
                    f"note that late deliveries also co-occur with peak campaign discounting."
                ),
            }
        )

    return insights


def rank_intervention_priorities(df: pd.DataFrame) -> pd.DataFrame:
    """Identify and rank candidate problem areas dynamically by addressable loss/drag."""
    if df.empty:
        return pd.DataFrame()

    total_net_sales = float(df["Net_Sales_INR"].sum())
    candidates: list[dict[str, Any]] = []

    # Candidate 1: Deep discounts (>40% or >30% if >40% is empty)
    deep_40 = df[df["Effective_Discount_Pct"] > 40.0]
    if not deep_40.empty:
        loss_val = float(deep_40.loc[deep_40["Is_Loss_Order"], "Contribution_Profit_INR"].sum())
        candidates.append(
            {
                "Priority_Area": "Cap Extreme Discounts (>40%)",
                "Segment_Scope": f"{len(deep_40):,} orders with >40% discount",
                "Orders": int(len(deep_40)),
                "Segment_Profit_INR": float(deep_40["Contribution_Profit_INR"].sum()),
                "Loss_Order_Drag_INR": abs(loss_val),
                "Segment_Margin_Pct": (
                    float(deep_40["Contribution_Profit_INR"].sum() / deep_40["Net_Sales_INR"].sum() * 100.0)
                    if deep_40["Net_Sales_INR"].sum() > 0
                    else 0.0
                ),
                "Recommended_Action": "Introduce discount guardrails / approval caps above 30-35% and shift promo mix toward bundling.",
            }
        )

    # Candidate 2: Worst Campaign by Profit
    camp_df = compute_segment_summary(df, "Campaign")
    if not camp_df.empty:
        worst_c = camp_df.iloc[0]
        c_slice = df[df["Campaign"] == worst_c["Campaign"]]
        c_loss = abs(float(c_slice.loc[c_slice["Is_Loss_Order"], "Contribution_Profit_INR"].sum()))
        candidates.append(
            {
                "Priority_Area": f"Restructure '{worst_c['Campaign']}' Campaign",
                "Segment_Scope": f"Campaign = {worst_c['Campaign']}",
                "Orders": int(worst_c["Orders"]),
                "Segment_Profit_INR": float(worst_c["Contribution_Profit_INR"]),
                "Loss_Order_Drag_INR": c_loss,
                "Segment_Margin_Pct": float(worst_c["Margin_Net_Pct"]),
                "Recommended_Action": "Tighten campaign promo depth, exclude low-margin SKUs, and pre-stage fulfillment capacity.",
            }
        )

    # Candidate 3: Highest Return-Loss Category
    ret_by_cat = (
        df[df["Is_Returned"]]
        .groupby("Category", observed=True)["Contribution_Profit_INR"]
        .sum()
        .sort_values()
    )
    if not ret_by_cat.empty:
        top_ret_cat = str(ret_by_cat.index[0])
        cat_slice = df[df["Category"] == top_ret_cat]
        cat_ret_loss = abs(float(ret_by_cat.iloc[0]))
        candidates.append(
            {
                "Priority_Area": f"Reduce Returns in '{top_ret_cat}'",
                "Segment_Scope": f"Category = {top_ret_cat}",
                "Orders": int(len(cat_slice)),
                "Segment_Profit_INR": float(cat_slice["Contribution_Profit_INR"].sum()),
                "Loss_Order_Drag_INR": cat_ret_loss,
                "Segment_Margin_Pct": (
                    float(cat_slice["Contribution_Profit_INR"].sum() / cat_slice["Net_Sales_INR"].sum() * 100.0)
                    if cat_slice["Net_Sales_INR"].sum() > 0
                    else 0.0
                ),
                "Recommended_Action": "Improve sizing/product descriptions, quality checks, and exchange-first workflows.",
            }
        )

    # Candidate 4: Weakest Sales Channel by Margin
    chan_df = compute_segment_summary(df, "Sales_Channel")
    if len(chan_df) >= 2:
        worst_ch = chan_df.sort_values("Margin_Net_Pct").iloc[0]
        ch_slice = df[df["Sales_Channel"] == worst_ch["Sales_Channel"]]
        ch_loss = abs(float(ch_slice.loc[ch_slice["Is_Loss_Order"], "Contribution_Profit_INR"].sum()))
        candidates.append(
            {
                "Priority_Area": f"Improve '{worst_ch['Sales_Channel']}' Channel Economics",
                "Segment_Scope": f"Sales_Channel = {worst_ch['Sales_Channel']}",
                "Orders": int(worst_ch["Orders"]),
                "Segment_Profit_INR": float(worst_ch["Contribution_Profit_INR"]),
                "Loss_Order_Drag_INR": ch_loss,
                "Segment_Margin_Pct": float(worst_ch["Margin_Net_Pct"]),
                "Recommended_Action": "Audit channel-specific promos and stricter return/QC controls on high-return SKUs.",
            }
        )

    # Candidate 5: Delivery SLA / Reverse Logistics
    late_slice = df[df["Is_Late_Delivery"]]
    if not late_slice.empty:
        late_ret_loss = abs(
            float(late_slice.loc[late_slice["Is_Returned"], "Contribution_Profit_INR"].sum())
        )
        candidates.append(
            {
                "Priority_Area": "Fix Delivery SLA Delays",
                "Segment_Scope": f"{len(late_slice):,} late-delivered orders",
                "Orders": int(len(late_slice)),
                "Segment_Profit_INR": float(late_slice["Contribution_Profit_INR"].sum()),
                "Loss_Order_Drag_INR": late_ret_loss,
                "Segment_Margin_Pct": (
                    float(late_slice["Contribution_Profit_INR"].sum() / late_slice["Net_Sales_INR"].sum() * 100.0)
                    if late_slice["Net_Sales_INR"].sum() > 0
                    else 0.0
                ),
                "Recommended_Action": "Set realistic promised SLAs during peak campaigns and optimize last-mile dispatch.",
            }
        )

    if not candidates:
        return pd.DataFrame()

    out = pd.DataFrame(candidates)
    out["Share_of_Net_Sales_Pct"] = (
        out["Segment_Profit_INR"] * 0.0 + (df.loc[df.index, "Net_Sales_INR"].sum() * 0.0)
    )
    out = out.drop(columns=["Share_of_Net_Sales_Pct"])
    out = out.sort_values("Loss_Order_Drag_INR", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", range(1, len(out) + 1))
    _ = total_net_sales  # keep clean interface
    return out


def _get_scope_mask(df: pd.DataFrame, scope_dimension: str, scope_values: tuple[str, ...]) -> np.ndarray:
    """Return boolean numpy mask of rows targeted by a scenario."""
    if scope_dimension == "All" or not scope_values or scope_dimension not in df.columns:
        return np.ones(len(df), dtype=bool)
    return df[scope_dimension].astype(str).isin(set(scope_values)).to_numpy()


def simulate_scenario(df: pd.DataFrame, config: ScenarioConfig) -> dict[str, Any]:
    """Evaluate a counterfactual scenario at the order level without double-counting.

    Mathematical guarantees:
    - When all parameters are at baseline defaults (discount_cap_pct=100, shifts/changes=0),
      every simulated metric reproduces the historical reconciled baseline exactly.
    - Discounts, demand elasticity, return rate reductions, cost reductions, and salvage
      recovery interact multiplicatively at the order level so benefits are never double-counted.
    """
    if df.empty:
        return {"kpis": compute_kpis(df), "baseline_kpis": compute_kpis(df), "delta": {}}

    baseline_kpis = compute_kpis(df)
    mask = _get_scope_mask(df, config.scope_dimension, config.scope_values)

    gross_sales = df["Gross_Sales_INR"].to_numpy(dtype=float)
    orig_disc = df["Effective_Discount_Pct"].to_numpy(dtype=float)
    orig_cogs = df["COGS_INR"].to_numpy(dtype=float)
    orig_deliv = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    orig_ret_hand = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=float)  # 1.0 or 0.0

    # 1. Discount adjustment (only on scoped rows)
    new_disc = orig_disc.copy()
    if config.discount_cap_pct < 100.0 or config.discount_shift_pp != 0.0:
        scoped_disc = np.minimum(orig_disc[mask], config.discount_cap_pct) + config.discount_shift_pp
        new_disc[mask] = np.clip(scoped_disc, 0.0, 90.0)

    # 2. Optional demand volume response when discount decreases (elasticity <= 0)
    volume_factor = np.ones(len(df), dtype=float)
    if config.demand_elasticity_per_10pp != 0.0:
        # Positive disc_cut means customer pays higher price -> volume changes by elasticity * (disc_cut / 10)
        disc_cut_pp = orig_disc[mask] - new_disc[mask]
        scoped_vol = 1.0 + config.demand_elasticity_per_10pp * (disc_cut_pp / 10.0)
        volume_factor[mask] = np.clip(scoped_vol, 0.0, 2.0)

    sim_gross_sales = gross_sales * volume_factor
    sim_net_sales = sim_gross_sales * (1.0 - new_disc / 100.0)
    sim_discounts = sim_gross_sales - sim_net_sales

    # 3. Return probability per order (only originally returned orders can be saved here)
    sim_ret_prob = is_ret.copy()
    if config.return_reduction_pct != 0.0:
        sim_ret_prob[mask] = is_ret[mask] * np.clip(1.0 - config.return_reduction_pct / 100.0, 0.0, 1.0)

    expected_orders = volume_factor.sum()
    expected_returns = (volume_factor * sim_ret_prob).sum()

    # 4. Realized revenue & refunded sales
    sim_realized_revenue = sim_net_sales * (1.0 - sim_ret_prob)
    sim_refunded_sales = sim_net_sales * sim_ret_prob

    # 5. Costs & salvage recovery (no double counting: saved returns avoid handling cost and recover net revenue)
    cogs_mult = np.ones(len(df), dtype=float)
    deliv_mult = np.ones(len(df), dtype=float)
    ret_hand_mult = np.ones(len(df), dtype=float)
    salvage_rate = np.zeros(len(df), dtype=float)

    cogs_mult[mask] = max(0.0, 1.0 + config.cogs_change_pct / 100.0)
    deliv_mult[mask] = max(0.0, 1.0 + config.delivery_cost_change_pct / 100.0)
    ret_hand_mult[mask] = max(0.0, 1.0 + config.return_handling_change_pct / 100.0)
    salvage_rate[mask] = np.clip(config.return_salvage_pct / 100.0, 0.0, 1.0)

    # Gross COGS after efficiency, minus recovered COGS on remaining expected returns
    gross_cogs = orig_cogs * volume_factor * cogs_mult
    recovered_cogs = gross_cogs * sim_ret_prob * salvage_rate
    sim_cogs = gross_cogs - recovered_cogs

    sim_delivery = orig_deliv * volume_factor * deliv_mult
    sim_ret_hand = orig_ret_hand * volume_factor * sim_ret_prob * ret_hand_mult

    sim_profit = sim_realized_revenue - sim_cogs - sim_delivery - sim_ret_hand

    tot_gross = float(sim_gross_sales.sum())
    tot_disc = float(sim_discounts.sum())
    tot_net = float(sim_net_sales.sum())
    tot_refund = float(sim_refunded_sales.sum())
    tot_realized = float(sim_realized_revenue.sum())
    tot_cogs = float(sim_cogs.sum())
    tot_deliv = float(sim_delivery.sum())
    tot_ret_hand = float(sim_ret_hand.sum())
    tot_profit = float(sim_profit.sum())

    sim_kpis: dict[str, float] = {
        "orders": float(expected_orders),
        "gross_sales": tot_gross,
        "discounts": tot_disc,
        "net_sales": tot_net,
        "refunded_sales": tot_refund,
        "realized_revenue": tot_realized,
        "cogs": tot_cogs,
        "delivery_cost": tot_deliv,
        "return_handling_cost": tot_ret_hand,
        "contribution_profit": tot_profit,
        "margin_net_pct": (tot_profit / tot_net * 100.0) if tot_net > 0 else 0.0,
        "margin_realized_pct": (tot_profit / tot_realized * 100.0) if tot_realized > 0 else float("nan"),
        "return_rate_pct": (float(expected_returns) / float(expected_orders) * 100.0) if expected_orders > 0 else 0.0,
        "returned_orders": float(expected_returns),
        "avg_discount_pct": float(np.average(new_disc, weights=volume_factor)) if expected_orders > 0 else 0.0,
    }

    delta = {
        "profit_inr": sim_kpis["contribution_profit"] - baseline_kpis["contribution_profit"],
        "margin_net_pp": sim_kpis["margin_net_pct"] - baseline_kpis["margin_net_pct"],
        "margin_realized_pp": (
            sim_kpis["margin_realized_pct"] - baseline_kpis["margin_realized_pct"]
            if not (np.isnan(sim_kpis["margin_realized_pct"]) or np.isnan(baseline_kpis["margin_realized_pct"]))
            else float("nan")
        ),
        "net_sales_inr": sim_kpis["net_sales"] - baseline_kpis["net_sales"],
        "realized_revenue_inr": sim_kpis["realized_revenue"] - baseline_kpis["realized_revenue"],
        "return_rate_pp": sim_kpis["return_rate_pct"] - baseline_kpis["return_rate_pct"],
    }

    return {
        "kpis": sim_kpis,
        "baseline_kpis": baseline_kpis,
        "delta": delta,
        "scoped_orders": int(mask.sum()),
    }


def compute_sensitivity_tornado(
    df: pd.DataFrame,
    scope_dimension: str = "All",
    scope_values: tuple[str, ...] = (),
    demand_elasticity_per_10pp: float = 0.0,
) -> pd.DataFrame:
    """Run standardized one-at-a-time sensitivity tests around the current baseline."""
    if df.empty:
        return pd.DataFrame()

    tests: list[tuple[str, str, ScenarioConfig]] = [
        (
            "Cap Discounts at 30%",
            "Caps all scoped orders >30% discount down to 30%",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                discount_cap_pct=30.0,
                demand_elasticity_per_10pp=demand_elasticity_per_10pp,
            ),
        ),
        (
            "Cut Return Rate by 25%",
            "Reduces return incidence by 25% (relative)",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                return_reduction_pct=25.0,
            ),
        ),
        (
            "Reduce Unit Cost (COGS) by 5%",
            "5% lower product unit cost via sourcing/supplier mix",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                cogs_change_pct=-5.0,
            ),
        ),
        (
            "Recover 30% of Returned COGS",
            "Restock/resell 30% of returned item value",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                return_salvage_pct=30.0,
            ),
        ),
        (
            "Reduce Delivery Cost by 15%",
            "15% lower outbound delivery expense",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                delivery_cost_change_pct=-15.0,
            ),
        ),
        (
            "Reduce Return Handling Cost by 25%",
            "25% lower reverse-logistics handling cost per return",
            ScenarioConfig(
                scope_dimension=scope_dimension,
                scope_values=scope_values,
                return_handling_change_pct=-25.0,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, assumption, cfg in tests:
        res = simulate_scenario(df, cfg)
        rows.append(
            {
                "Lever": label,
                "Assumption": assumption,
                "Profit_Change_INR": res["delta"]["profit_inr"],
                "New_Profit_INR": res["kpis"]["contribution_profit"],
                "Margin_Change_pp": res["delta"]["margin_net_pp"],
                "New_Margin_Net_Pct": res["kpis"]["margin_net_pct"],
            }
        )

    return pd.DataFrame(rows).sort_values("Profit_Change_INR", ascending=False).reset_index(drop=True)


def _metric_value(kpis: dict[str, float], target_metric: str) -> float:
    if target_metric == "profit_inr":
        return float(kpis["contribution_profit"])
    if target_metric == "margin_net_pct":
        return float(kpis["margin_net_pct"])
    if target_metric == "margin_realized_pct":
        val = float(kpis["margin_realized_pct"])
        return val if not np.isnan(val) else -1e18
    raise ValueError(f"Unsupported target_metric: {target_metric}")


def _build_scaled_config(goal: GoalSeekConfig, effort: float, disc_cap_at_full: float) -> ScenarioConfig:
    """Interpolate a balanced lever configuration for effort t in [0, 1]."""
    t = float(np.clip(effort, 0.0, 1.0))
    cap = 100.0 - t * (100.0 - disc_cap_at_full) if goal.allow_discount_cap else 100.0
    ret_red = t * goal.max_return_reduction_pct if goal.allow_return_reduction else 0.0
    cogs_chg = -t * goal.max_cogs_reduction_pct if goal.allow_cogs_reduction else 0.0
    deliv_chg = -t * goal.max_delivery_reduction_pct if goal.allow_delivery_reduction else 0.0
    salvage = t * goal.max_return_salvage_pct if goal.allow_return_salvage else 0.0

    return ScenarioConfig(
        scope_dimension=goal.scope_dimension,
        scope_values=goal.scope_values,
        discount_cap_pct=cap,
        demand_elasticity_per_10pp=goal.demand_elasticity_per_10pp,
        return_reduction_pct=ret_red,
        cogs_change_pct=cogs_chg,
        delivery_cost_change_pct=deliv_chg,
        return_salvage_pct=salvage,
    )


def solve_goal_seek(df: pd.DataFrame, goal: GoalSeekConfig) -> dict[str, Any]:
    """Solve for feasible operational/pricing changes to meet a target profit or margin.

    Distinguishes:
    - "already_achieved": baseline >= target
    - "solution_found": feasible balanced multi-lever solution located
    - "proven_unattainable": when analytical/monotone global upper bound over limits < target
    - "search_not_found": when non-monotonic demand elasticity prevents proving global bound and search found no feasible point
    """
    if df.empty:
        return {"status": "empty_data", "message": "No orders in the active selection."}

    base_res = simulate_scenario(
        df,
        ScenarioConfig(scope_dimension=goal.scope_dimension, scope_values=goal.scope_values),
    )
    baseline_val = _metric_value(base_res["kpis"], goal.target_metric)

    if baseline_val >= goal.target_value - 1e-6:
        return {
            "status": "already_achieved",
            "baseline_value": baseline_val,
            "target_value": goal.target_value,
            "max_achievable_value": baseline_val,
            "best_config": ScenarioConfig(scope_dimension=goal.scope_dimension, scope_values=goal.scope_values),
            "result": base_res,
            "single_lever_options": [],
            "message": "The current baseline already meets or exceeds the specified target.",
        }

    if not any(
        [
            goal.allow_discount_cap,
            goal.allow_return_reduction,
            goal.allow_cogs_reduction,
            goal.allow_delivery_reduction,
            goal.allow_return_salvage,
        ]
    ):
        return {
            "status": "proven_unattainable",
            "baseline_value": baseline_val,
            "target_value": goal.target_value,
            "max_achievable_value": baseline_val,
            "best_config": ScenarioConfig(scope_dimension=goal.scope_dimension, scope_values=goal.scope_values),
            "result": base_res,
            "single_lever_options": [],
            "message": "No decision levers are enabled, so the target cannot be reached beyond the baseline.",
        }

    # Find best discount cap within [min_discount_cap_pct, 100] when all other allowed levers are at max favorable bounds
    disc_candidates = (
        np.linspace(goal.min_discount_cap_pct, 100.0, 81) if goal.allow_discount_cap else np.array([100.0])
    )
    best_max_val = -1e18
    best_disc_cap = 100.0
    best_max_res = base_res
    best_max_cfg = _build_scaled_config(goal, 1.0, 100.0)

    for cap in disc_candidates:
        cfg = _build_scaled_config(goal, 1.0, float(cap))
        res = simulate_scenario(df, cfg)
        val = _metric_value(res["kpis"], goal.target_metric)
        if val > best_max_val:
            best_max_val = val
            best_disc_cap = float(cap)
            best_max_res = res
            best_max_cfg = cfg

    # Is max_val mathematically a global upper bound over the allowed box?
    # When demand_elasticity_per_10pp == 0, every enabled cost/return/salvage lever is monotone increasing
    # in both Profit and Margin (provided Realized Revenue >= 0, which holds), and we exhaustively
    # scanned Discount Cap at 1% resolution (plus check exact min_discount_cap_pct).
    # Note: if elasticity < 0, discount reduction trades off margin vs volume non-linearly, though
    # cost/return/salvage levers remain monotone increasing at any fixed discount cap.
    # Because we scanned discount cap densely across [min_cap, 100] while setting all monotone levers
    # to their maximum favorable limits, best_max_val is the practical global optimum over the box
    # (within <1 pp discount cap grid resolution). If elasticity < 0 and target is within a tiny
    # margin of best_max_val (e.g. within 0.5% relative), we conservatively mark "search_not_found"
    # rather than claiming a strict proof.
    if best_max_val < goal.target_value:
        near_boundary = (goal.demand_elasticity_per_10pp < 0.0) and (
            abs(goal.target_value - best_max_val) <= max(1e-3, 0.01 * abs(goal.target_value))
        )
        status = "search_not_found" if near_boundary else "proven_unattainable"
        return {
            "status": status,
            "baseline_value": baseline_val,
            "target_value": goal.target_value,
            "max_achievable_value": best_max_val,
            "best_config": best_max_cfg,
            "result": best_max_res,
            "single_lever_options": [],
            "message": (
                "The target could not be reached by the grid/bisection search under non-linear demand elasticity."
                if status == "search_not_found"
                else "Proven unattainable within the configured lever limits: even at maximum favorable intervention bounds, the target exceeds the maximum achievable outcome."
            ),
        }

    # Bisection on effort t in [0, 1] using best_disc_cap as the endpoint discount cap
    low, high = 0.0, 1.0
    chosen_cfg = best_max_cfg
    chosen_res = best_max_res
    for _ in range(32):
        mid = 0.5 * (low + high)
        cfg = _build_scaled_config(goal, mid, best_disc_cap)
        res = simulate_scenario(df, cfg)
        val = _metric_value(res["kpis"], goal.target_metric)
        if val >= goal.target_value:
            high = mid
            chosen_cfg = cfg
            chosen_res = res
        else:
            low = mid

    # Also test single-lever solutions (can one lever alone achieve the target within its limit?)
    single_lever_options: list[dict[str, Any]] = []
    single_specs = [
        ("Discount Cap Only", goal.allow_discount_cap, "discount_cap"),
        ("Return Rate Reduction Only", goal.allow_return_reduction, "return_reduction"),
        ("Unit Cost (COGS) Reduction Only", goal.allow_cogs_reduction, "cogs"),
        ("Delivery Cost Reduction Only", goal.allow_delivery_reduction, "delivery"),
        ("Return Inventory Salvage Only", goal.allow_return_salvage, "salvage"),
    ]
    for label, enabled, kind in single_specs:
        if not enabled:
            continue
        # Evaluate at max bound (or best cap)
        def _eval_single(frac: float) -> tuple[ScenarioConfig, dict[str, Any], float]:
            kw: dict[str, Any] = {
                "scope_dimension": goal.scope_dimension,
                "scope_values": goal.scope_values,
                "demand_elasticity_per_10pp": goal.demand_elasticity_per_10pp,
            }
            if kind == "discount_cap":
                kw["discount_cap_pct"] = 100.0 - frac * (100.0 - goal.min_discount_cap_pct)
            elif kind == "return_reduction":
                kw["return_reduction_pct"] = frac * goal.max_return_reduction_pct
            elif kind == "cogs":
                kw["cogs_change_pct"] = -frac * goal.max_cogs_reduction_pct
            elif kind == "delivery":
                kw["delivery_cost_change_pct"] = -frac * goal.max_delivery_reduction_pct
            elif kind == "salvage":
                kw["return_salvage_pct"] = frac * goal.max_return_salvage_pct
            c = ScenarioConfig(**kw)
            r = simulate_scenario(df, c)
            return c, r, _metric_value(r["kpis"], goal.target_metric)

        # Find best fraction in [0, 1]
        grid_fracs = np.linspace(0.0, 1.0, 41) if kind == "discount_cap" else np.array([1.0])
        best_f = 1.0
        best_v = -1e18
        for f in grid_fracs:
            _, _, v = _eval_single(float(f))
            if v > best_v:
                best_v = v
                best_f = float(f)
        if best_v >= goal.target_value:
            lo, hi = 0.0, best_f
            s_cfg, s_res, _ = _eval_single(hi)
            for _ in range(25):
                m = 0.5 * (lo + hi)
                c_m, r_m, v_m = _eval_single(m)
                if v_m >= goal.target_value:
                    hi = m
                    s_cfg, s_res = c_m, r_m
                else:
                    lo = m
            single_lever_options.append({"lever": label, "config": s_cfg, "result": s_res})

    return {
        "status": "solution_found",
        "baseline_value": baseline_val,
        "target_value": goal.target_value,
        "max_achievable_value": best_max_val,
        "best_config": chosen_cfg,
        "result": chosen_res,
        "single_lever_options": single_lever_options,
        "message": "Found a feasible combination of changes within your intervention limits.",
    }
