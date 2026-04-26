"""
utils.py
Utility functions: formatting, report export, color helpers.
"""

import pandas as pd
import io
from typing import Optional


def format_inr(value: float) -> str:
    """Format a number as Indian Rupees with comma formatting."""
    if pd.isna(value):
        return "N/A"
    if abs(value) >= 1_00_00_000:  # 1 crore
        return f"₹{value / 1_00_00_000:.2f} Cr"
    elif abs(value) >= 1_00_000:  # 1 lakh
        return f"₹{value / 1_00_000:.2f} L"
    else:
        return f"₹{value:,.0f}"


def color_net_cf(val: float) -> str:
    """Return green/red color string based on value sign."""
    return "color: green" if val >= 0 else "color: red"


def export_to_csv(df: pd.DataFrame) -> bytes:
    """Export DataFrame to CSV bytes for Streamlit download."""
    return df.to_csv(index=False).encode("utf-8")


def export_to_excel(
    df_actuals: pd.DataFrame,
    df_forecast: pd.DataFrame,
    df_risks: Optional[pd.DataFrame] = None,
) -> bytes:
    """
    Export actuals, forecast, and risks to a multi-sheet Excel file.
    Returns bytes for Streamlit download button.
    """
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_actuals.to_excel(writer, sheet_name="Actuals", index=False)
        df_forecast.to_excel(writer, sheet_name="Forecast", index=False)
        if df_risks is not None and not df_risks.empty:
            df_risks.to_excel(writer, sheet_name="Risk Alerts", index=False)
    return output.getvalue()


def get_risk_color(severity: str) -> str:
    """Map severity label to hex color for display."""
    if "High" in severity:
        return "#FF4B4B"
    elif "Medium" in severity:
        return "#FFA500"
    elif "Low" in severity:
        return "#FFD700"
    else:
        return "#00C49F"


def style_dataframe(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    """Apply basic styling to a DataFrame for Streamlit display."""
    return df.style.format(
        {col: lambda x: format_inr(x) for col in numeric_cols if col in df.columns}
    )