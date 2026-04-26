"""
forecasting.py
Generates cash flow forecasts using:
- Linear Regression (scikit-learn)
- Moving Average Baseline
- Prophet (optional, if installed)
"""

import pandas as pd
import numpy as np
from datetime import timedelta
from typing import Tuple, Optional


def forecast_linear_regression(df: pd.DataFrame, periods: int = 8) -> pd.DataFrame:
    """
    Forecast Closing_Balance using linear regression on time index.
    Returns a DataFrame with Date and Forecast_Balance columns.
    """
    from sklearn.linear_model import LinearRegression

    df_clean = df[["Date", "Closing_Balance"]].dropna().copy()
    df_clean = df_clean.sort_values("Date").reset_index(drop=True)

    # Create numeric time index
    df_clean["time_idx"] = np.arange(len(df_clean))

    X = df_clean[["time_idx"]].values
    y = df_clean["Closing_Balance"].values

    model = LinearRegression()
    model.fit(X, y)

    # Future periods
    last_idx = df_clean["time_idx"].max()
    last_date = df_clean["Date"].max()

    # Infer frequency (weekly default)
    if len(df_clean) >= 2:
        freq_days = int((df_clean["Date"].iloc[-1] - df_clean["Date"].iloc[0]).days / (len(df_clean) - 1))
    else:
        freq_days = 7

    future_idxs = np.arange(last_idx + 1, last_idx + periods + 1).reshape(-1, 1)
    future_dates = [last_date + timedelta(days=freq_days * (i + 1)) for i in range(periods)]
    future_preds = model.predict(future_idxs)

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast_Balance": future_preds,
        "Method": "Linear Regression"
    })

    # Also add actuals with fitted values
    actual_preds = model.predict(X)
    fitted_df = pd.DataFrame({
        "Date": df_clean["Date"],
        "Actual_Balance": y,
        "Fitted_Balance": actual_preds
    })

    return forecast_df, fitted_df


def forecast_moving_average(df: pd.DataFrame, periods: int = 8, window: int = 4) -> pd.DataFrame:
    """
    Simple moving average forecast.
    Each future period = mean of last `window` closing balances.
    """
    df_clean = df[["Date", "Closing_Balance"]].dropna().copy()
    df_clean = df_clean.sort_values("Date").reset_index(drop=True)

    if len(df_clean) >= 2:
        freq_days = int((df_clean["Date"].iloc[-1] - df_clean["Date"].iloc[0]).days / (len(df_clean) - 1))
    else:
        freq_days = 7

    last_date = df_clean["Date"].max()
    values = list(df_clean["Closing_Balance"].values)

    future_dates = []
    future_preds = []

    for i in range(periods):
        ma = np.mean(values[-window:])
        future_preds.append(ma)
        future_dates.append(last_date + timedelta(days=freq_days * (i + 1)))
        values.append(ma)

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast_Balance": future_preds,
        "Method": "Moving Average"
    })

    return forecast_df


def forecast_prophet(df: pd.DataFrame, periods: int = 8) -> Optional[pd.DataFrame]:
    """
    Prophet-based forecast (if installed).
    Returns None if Prophet is not available.
    """
    try:
        from prophet import Prophet

        df_clean = df[["Date", "Closing_Balance"]].dropna().copy()
        df_clean = df_clean.rename(columns={"Date": "ds", "Closing_Balance": "y"})
        df_clean["ds"] = pd.to_datetime(df_clean["ds"])

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.1
        )
        model.fit(df_clean)

        if len(df_clean) >= 2:
            freq_days = int((df_clean["ds"].iloc[-1] - df_clean["ds"].iloc[0]).days / (len(df_clean) - 1))
        else:
            freq_days = 7

        freq = f"{freq_days}D"
        future = model.make_future_dataframe(periods=periods, freq=freq)
        forecast = model.predict(future)

        forecast_df = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods).copy()
        forecast_df = forecast_df.rename(columns={
            "ds": "Date",
            "yhat": "Forecast_Balance",
            "yhat_lower": "Lower_CI",
            "yhat_upper": "Upper_CI"
        })
        forecast_df["Method"] = "Prophet"
        return forecast_df

    except ImportError:
        return None
    except Exception:
        return None


def run_forecast(df: pd.DataFrame, method: str = "Linear Regression", periods: int = 8):
    """
    Main forecasting dispatcher.
    Returns (forecast_df, fitted_df or None).
    """
    if method == "Linear Regression":
        return forecast_linear_regression(df, periods)
    elif method == "Moving Average":
        ma_df = forecast_moving_average(df, periods)
        return ma_df, None
    elif method == "Prophet":
        prophet_df = forecast_prophet(df, periods)
        if prophet_df is None:
            # Fallback to linear regression
            return forecast_linear_regression(df, periods)
        return prophet_df, None
    else:
        return forecast_linear_regression(df, periods)