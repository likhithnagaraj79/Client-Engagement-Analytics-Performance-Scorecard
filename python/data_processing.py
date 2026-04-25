"""
data_processing.py
------------------
Deloitte Client Engagement Analytics — ETL & Data Processing Module

Reads raw CSV files (timesheet, CRM, resource allocation),
merges them, engineers KPI features, and writes the processed
analytics dataset used by the Tableau dashboard and risk model.

Usage:
    python data_processing.py
    python data_processing.py --data-dir ../data  --output-dir ../data/processed
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "..", "data")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "..", "data", "processed")


# ---------------------------------------------------------------------------
# 1. Load raw sources
# ---------------------------------------------------------------------------

def load_timesheet(raw_dir: str) -> pd.DataFrame:
    """Load and validate timesheet_data.csv."""
    path = os.path.join(raw_dir, "raw", "timesheet_data.csv")
    df = pd.read_csv(path, parse_dates=["week_ending"])
    required = {
        "engagement_id", "consultant_id", "billable_hours",
        "non_billable_hours", "total_hours"
    }
    _assert_columns(df, required, "timesheet_data.csv")
    return df


def load_crm(raw_dir: str) -> pd.DataFrame:
    """Load and validate crm_data.csv."""
    path = os.path.join(raw_dir, "raw", "crm_data.csv")
    df = pd.read_csv(
        path,
        parse_dates=["start_date", "planned_end_date", "revised_end_date",
                     "last_csat_survey_date"]
    )
    required = {
        "engagement_id", "budget_usd", "contracted_revenue_usd",
        "invoiced_to_date_usd", "client_satisfaction_score", "nps_score",
        "status", "planned_end_date", "revised_end_date"
    }
    _assert_columns(df, required, "crm_data.csv")
    return df


def load_resource_allocation(raw_dir: str) -> pd.DataFrame:
    """Load and validate resource_allocation.csv."""
    path = os.path.join(raw_dir, "raw", "resource_allocation.csv")
    df = pd.read_csv(
        path,
        parse_dates=["allocation_start", "allocation_end"]
    )
    required = {
        "engagement_id", "consultant_id", "cost_rate_per_day_usd",
        "bill_rate_per_day_usd", "actual_days_to_date",
        "total_forecast_cost", "total_forecast_revenue"
    }
    _assert_columns(df, required, "resource_allocation.csv")
    return df


def _assert_columns(df: pd.DataFrame, required: set, source: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[{source}] Missing columns: {missing}")


# ---------------------------------------------------------------------------
# 2. Aggregate / Summarise
# ---------------------------------------------------------------------------

def aggregate_timesheet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll up timesheet records to engagement level.
    Produces: total_billable_hours, total_non_billable_hours,
              total_hours, total_consultants, utilization_rate_pct
    """
    agg = (
        df.groupby("engagement_id")
        .agg(
            total_billable_hours=("billable_hours", "sum"),
            total_non_billable_hours=("non_billable_hours", "sum"),
            total_hours=("total_hours", "sum"),
            total_consultants=("consultant_id", "nunique"),
        )
        .reset_index()
    )
    agg["utilization_rate_pct"] = np.where(
        agg["total_hours"] == 0,
        0.0,
        (agg["total_billable_hours"] / agg["total_hours"] * 100).round(1)
    )
    return agg


def aggregate_resources(df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll up resource allocation to engagement level.
    Produces: forecast_total_cost_usd, forecast_total_revenue_usd,
              avg_cost_rate_usd, avg_bill_rate_usd,
              total_actual_days, forecast_days_remaining
    """
    agg = (
        df.groupby("engagement_id")
        .agg(
            forecast_total_cost_usd=("total_forecast_cost", "sum"),
            forecast_total_revenue_usd=("total_forecast_revenue", "sum"),
            avg_cost_rate_usd=("cost_rate_per_day_usd", "mean"),
            avg_bill_rate_usd=("bill_rate_per_day_usd", "mean"),
            total_actual_days=("actual_days_to_date", "sum"),
            forecast_days_remaining=("forecast_days_remaining", "sum"),
        )
        .reset_index()
    )
    agg["avg_cost_rate_usd"] = agg["avg_cost_rate_usd"].round(0)
    agg["avg_bill_rate_usd"] = agg["avg_bill_rate_usd"].round(0)
    return agg


# ---------------------------------------------------------------------------
# 3. Merge
# ---------------------------------------------------------------------------

def merge_sources(
    timesheet_agg: pd.DataFrame,
    crm: pd.DataFrame,
    resource_agg: pd.DataFrame
) -> pd.DataFrame:
    """Three-way inner join on engagement_id."""
    df = crm.merge(timesheet_agg, on="engagement_id", how="inner")
    df = df.merge(resource_agg, on="engagement_id", how="inner")
    return df


# ---------------------------------------------------------------------------
# 4. Feature Engineering — Financial KPIs
# ---------------------------------------------------------------------------

def engineer_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive:
      - budget_consumed_pct    : forecast cost as % of budget
      - days_overrun           : calendar days between planned and revised end
      - profit_margin_pct      : (revenue - cost) / revenue * 100
      - total_cost_to_date_usd : actual days * avg cost rate
    """
    df = df.copy()

    # Budget consumption
    df["budget_consumed_pct"] = np.where(
        df["budget_usd"] == 0,
        0.0,
        (df["forecast_total_cost_usd"] / df["budget_usd"] * 100).round(1)
    )

    # Days overrun (positive = late, 0 = on schedule or early)
    df["days_overrun"] = (
        (df["revised_end_date"] - df["planned_end_date"])
        .dt.days.clip(lower=0)
        .fillna(0)
        .astype(int)
    )

    # Forecast profit margin
    df["profit_margin_pct"] = np.where(
        df["forecast_total_revenue_usd"] == 0,
        0.0,
        (
            (df["forecast_total_revenue_usd"] - df["forecast_total_cost_usd"])
            / df["forecast_total_revenue_usd"]
            * 100
        ).round(1)
    )

    # Actual cost to date
    df["total_cost_to_date_usd"] = (
        df["total_actual_days"] * df["avg_cost_rate_usd"]
    ).round(0)

    return df


# ---------------------------------------------------------------------------
# 5. Column Selection & Ordering
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS = [
    "engagement_id", "project_name", "client_name", "industry",
    "service_line", "engagement_manager", "start_date", "planned_end_date",
    "revised_end_date", "status", "budget_usd", "contracted_revenue_usd",
    "invoiced_to_date_usd", "total_cost_to_date_usd",
    "total_billable_hours", "total_non_billable_hours", "total_hours",
    "utilization_rate_pct", "budget_consumed_pct", "days_overrun",
    "profit_margin_pct", "client_satisfaction_score", "nps_score",
    "account_tier", "total_consultants", "avg_bill_rate_usd",
    "forecast_total_cost_usd", "forecast_total_revenue_usd",
    "forecast_profit_margin_pct",
]


def select_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["forecast_profit_margin_pct"] = df["profit_margin_pct"]
    available = [c for c in OUTPUT_COLUMNS if c in df.columns]
    return df[available]


# ---------------------------------------------------------------------------
# 6. Write outputs
# ---------------------------------------------------------------------------

def write_outputs(df: pd.DataFrame, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    analytics_path = os.path.join(output_dir, "engagement_analytics_output.csv")
    df.to_csv(analytics_path, index=False)
    print(f"[OK] Analytics output written → {analytics_path}  ({len(df)} rows)")

    at_risk = df[df["status"].isin(["At Risk", "Critical"])]
    at_risk_path = os.path.join(output_dir, "at_risk_projects_alert.csv")
    at_risk.to_csv(at_risk_path, index=False)
    print(f"[OK] At-risk alert written  → {at_risk_path}  ({len(at_risk)} rows)")


# ---------------------------------------------------------------------------
# 7. Summary Statistics (printed to console for QA)
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("ENGAGEMENT ANALYTICS — PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total engagements processed : {len(df)}")
    print(f"Status breakdown:")
    print(df["status"].value_counts().to_string())
    print(f"\nAverage utilisation rate    : {df['utilization_rate_pct'].mean():.1f}%")
    print(f"Average profit margin       : {df['profit_margin_pct'].mean():.1f}%")
    print(f"Average client satisfaction : {df['client_satisfaction_score'].mean():.2f} / 5.0")
    print(f"Total billable hours        : {df['total_billable_hours'].sum():,.0f}")
    print(f"Total forecast revenue      : ${df['forecast_total_revenue_usd'].sum():,.0f}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: str, output_dir: str) -> pd.DataFrame:
    print("[1/6] Loading raw data sources ...")
    ts_raw   = load_timesheet(data_dir)
    crm_raw  = load_crm(data_dir)
    res_raw  = load_resource_allocation(data_dir)

    print("[2/6] Aggregating timesheet data ...")
    ts_agg   = aggregate_timesheet(ts_raw)

    print("[3/6] Aggregating resource allocation data ...")
    res_agg  = aggregate_resources(res_raw)

    print("[4/6] Merging data sources ...")
    merged   = merge_sources(ts_agg, crm_raw, res_agg)

    print("[5/6] Engineering KPI features ...")
    processed = engineer_kpis(merged)
    final     = select_output_columns(processed)

    print_summary(final)

    print("[6/6] Writing output files ...")
    write_outputs(final, output_dir)

    return final


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deloitte Engagement Analytics — ETL Pipeline"
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Root data directory (must contain raw/ sub-folder)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where processed CSVs are written",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.data_dir, args.output_dir)
