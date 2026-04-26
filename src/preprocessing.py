"""
preprocessing.py
Cleans and prepares raw cash flow data for analysis and forecasting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List


REQUIRED_COLUMNS = [
    "Date", "Opening_Balance", "Cash_Inflow",
    "Cash_Outflow", "Net_Cash_Flow", "Closing_Balance"
]

OPTIONAL_COLUMNS = ["Customer_Vendor", "Category", "Payment_Status"]


def validate_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Check if required columns are present.
    Returns (is_valid, missing_columns).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
    1. Parse dates
    2. Convert amounts to numeric
    3. Drop rows with missing critical values
    4. Recalculate Net_Cash_Flow and Closing_Balance if needed
    5. Sort by date
    6. Add rolling metrics
    """
    df = df.copy()

    # 1. Parse dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # 2. Convert numeric columns
    numeric_cols = ["Opening_Balance", "Cash_Inflow", "Cash_Outflow",
                    "Net_Cash_Flow", "Closing_Balance"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")

    # 3. Drop rows missing critical financial values
    df = df.dropna(subset=["Cash_Inflow", "Cash_Outflow"])

    # 4. Recalculate derived columns for accuracy
    df["Net_Cash_Flow"] = df["Cash_Inflow"] - df["Cash_Outflow"]

    # Recalculate Closing_Balance as cumulative
    if "Opening_Balance" in df.columns:
        df = df.sort_values("Date").reset_index(drop=True)
        for i in range(len(df)):
            if i == 0:
                df.loc[i, "Closing_Balance"] = df.loc[i, "Opening_Balance"] + df.loc[i, "Net_Cash_Flow"]
            else:
                df.loc[i, "Opening_Balance"] = df.loc[i - 1, "Closing_Balance"]
                df.loc[i, "Closing_Balance"] = df.loc[i, "Opening_Balance"] + df.loc[i, "Net_Cash_Flow"]

    # 5. Sort by date
    df = df.sort_values("Date").reset_index(drop=True)

    # 6. Rolling metrics
    df["Rolling_30d_NetCF"] = df["Net_Cash_Flow"].rolling(window=4, min_periods=1).mean()
    df["Inflow_MoM_Growth"] = df["Cash_Inflow"].pct_change() * 100
    df["Outflow_MoM_Growth"] = df["Cash_Outflow"].pct_change() * 100

    # Standardize category if present
    if "Category" in df.columns:
        df["Category"] = df["Category"].str.strip().str.title()

    return df


def get_summary_kpis(df: pd.DataFrame) -> dict:
    """
    Calculate top-level summary KPIs from cleaned data.
    """
    total_inflow = df["Cash_Inflow"].sum()
    total_outflow = df["Cash_Outflow"].sum()
    net_position = df["Net_Cash_Flow"].sum()
    avg_balance = df["Closing_Balance"].mean()
    min_balance = df["Closing_Balance"].min()
    max_balance = df["Closing_Balance"].max()
    latest_balance = df["Closing_Balance"].iloc[-1]
    avg_inflow = df["Cash_Inflow"].mean()
    avg_outflow = df["Cash_Outflow"].mean()

    # Inflow/outflow ratio
    ratio = round(total_inflow / total_outflow, 2) if total_outflow > 0 else None

    # Periods with negative net cash flow
    negative_periods = int((df["Net_Cash_Flow"] < 0).sum())

    return {
        "total_inflow": total_inflow,
        "total_outflow": total_outflow,
        "net_position": net_position,
        "avg_balance": avg_balance,
        "min_balance": min_balance,
        "max_balance": max_balance,
        "latest_balance": latest_balance,
        "avg_inflow": avg_inflow,
        "avg_outflow": avg_outflow,
        "inflow_outflow_ratio": ratio,
        "negative_periods": negative_periods,
        "total_periods": len(df),
        "date_range_start": df["Date"].min(),
        "date_range_end": df["Date"].max(),
    }


def get_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize inflow/outflow by category if available."""
    if "Category" not in df.columns:
        return pd.DataFrame()

    summary = df.groupby("Category").agg(
        Total_Inflow=("Cash_Inflow", "sum"),
        Total_Outflow=("Cash_Outflow", "sum"),
        Transactions=("Date", "count")
    ).reset_index()
    summary["Net"] = summary["Total_Inflow"] - summary["Total_Outflow"]
    return summary.sort_values("Total_Outflow", ascending=False)