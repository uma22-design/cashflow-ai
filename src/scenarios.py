"""
scenarios.py
Applies business assumption sliders to the forecast to generate
Base Case, Best Case, and Worst Case scenario projections.
"""

import pandas as pd
import numpy as np
from typing import Dict


def apply_scenario(
    forecast_df: pd.DataFrame,
    sales_growth_pct: float = 0.0,
    receivable_delay_days: int = 0,
    expense_growth_pct: float = 0.0,
    vendor_delay_days: int = 0,
    avg_inflow: float = 100000,
    avg_outflow: float = 100000,
) -> pd.DataFrame:
    """
    Apply scenario assumptions to a forecast DataFrame.

    Parameters:
    - sales_growth_pct: % increase or decrease in inflows
    - receivable_delay_days: delays reduce inflow in near-term (proxy: slight inflow reduction)
    - expense_growth_pct: % increase in outflows
    - vendor_delay_days: delays reduce outflow in near-term (proxy: slight outflow reduction)

    Returns modified forecast with adjusted Closing_Balance.
    """
    df = forecast_df.copy()

    # Convert receivable delay to inflow reduction factor
    # Every 7 days of delay ≈ 5% reduction in inflow for that period
    inflow_delay_penalty = (receivable_delay_days / 7) * 0.05

    # Vendor delay reduces outflows temporarily (positive for cash)
    outflow_delay_benefit = (vendor_delay_days / 7) * 0.04

    # Adjusted inflow impact (net change per period)
    inflow_change = avg_inflow * (sales_growth_pct / 100) - avg_inflow * inflow_delay_penalty
    outflow_change = avg_outflow * (expense_growth_pct / 100) - avg_outflow * outflow_delay_benefit

    # Cumulative impact on balance
    n = len(df)
    cumulative_impact = np.cumsum([inflow_change - outflow_change] * n)
    df["Forecast_Balance"] = df["Forecast_Balance"] + cumulative_impact

    return df


def generate_scenarios(
    base_forecast_df: pd.DataFrame,
    sales_growth_pct: float,
    receivable_delay_days: int,
    expense_growth_pct: float,
    vendor_delay_days: int,
    avg_inflow: float,
    avg_outflow: float,
) -> Dict[str, pd.DataFrame]:
    """
    Generate three scenario projections from slider inputs.

    Returns dict with keys: 'Base Case', 'Best Case', 'Worst Case'
    """
    # Base Case: exact slider values
    base = apply_scenario(
        base_forecast_df,
        sales_growth_pct=sales_growth_pct,
        receivable_delay_days=receivable_delay_days,
        expense_growth_pct=expense_growth_pct,
        vendor_delay_days=vendor_delay_days,
        avg_inflow=avg_inflow,
        avg_outflow=avg_outflow,
    )

    # Best Case: sales 5% higher, expenses 5% lower, no delays
    best = apply_scenario(
        base_forecast_df,
        sales_growth_pct=sales_growth_pct + 5,
        receivable_delay_days=max(0, receivable_delay_days - 7),
        expense_growth_pct=max(0, expense_growth_pct - 5),
        vendor_delay_days=vendor_delay_days,
        avg_inflow=avg_inflow,
        avg_outflow=avg_outflow,
    )

    # Worst Case: sales 5% lower, expenses 5% higher, longer delays
    worst = apply_scenario(
        base_forecast_df,
        sales_growth_pct=sales_growth_pct - 5,
        receivable_delay_days=receivable_delay_days + 14,
        expense_growth_pct=expense_growth_pct + 5,
        vendor_delay_days=vendor_delay_days,
        avg_inflow=avg_inflow,
        avg_outflow=avg_outflow,
    )

    return {
        "Base Case": base,
        "Best Case": best,
        "Worst Case": worst,
    }