"""
insights.py
Two responsibilities:
1. Rule-based risk detection (threshold alerts, trend flags)
2. AI-generated finance commentary via Groq API
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional


# ─────────────────────────────────────────────
# RISK DETECTION
# ─────────────────────────────────────────────

def detect_risks(
    df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    threshold: float = 300000,
) -> List[Dict]:
    """
    Detect risk conditions from historical and forecast data.
    Returns a list of risk alert dicts.
    """
    risks = []

    # 1. Forecast balance falls below threshold
    breach_rows = forecast_df[forecast_df["Forecast_Balance"] < threshold]
    if not breach_rows.empty:
        first_breach = breach_rows.iloc[0]
        risks.append({
            "Risk Type": "Low Balance Alert",
            "Severity": "🔴 High",
            "Detail": f"Projected balance drops below ₹{threshold:,.0f} "
                      f"around {first_breach['Date'].strftime('%d %b %Y')}.",
            "Action": "Review outflow schedule and accelerate collections."
        })

    # 2. Outflow growth outpacing inflow growth
    if len(df) >= 4:
        recent = df.tail(4)
        inflow_trend = recent["Cash_Inflow"].pct_change().mean()
        outflow_trend = recent["Cash_Outflow"].pct_change().mean()
        if outflow_trend > inflow_trend + 0.05:
            risks.append({
                "Risk Type": "Outflow Acceleration",
                "Severity": "🟠 Medium",
                "Detail": f"Outflows growing {outflow_trend*100:.1f}% vs inflows {inflow_trend*100:.1f}% "
                          f"over recent periods.",
                "Action": "Identify discretionary outflows. Review vendor payment terms."
            })

    # 3. Negative net cash flow streak
    if len(df) >= 3:
        last_3_net = df["Net_Cash_Flow"].tail(3).values
        if all(v < 0 for v in last_3_net):
            risks.append({
                "Risk Type": "Consecutive Negative Cash Flow",
                "Severity": "🔴 High",
                "Detail": "Net cash flow has been negative for 3 consecutive periods.",
                "Action": "Immediate working capital review required. Consider credit facility."
            })

    # 4. Balance volatility
    balance_std = df["Closing_Balance"].std()
    balance_mean = df["Closing_Balance"].mean()
    cv = balance_std / balance_mean if balance_mean > 0 else 0
    if cv > 0.25:
        risks.append({
            "Risk Type": "High Balance Volatility",
            "Severity": "🟡 Low",
            "Detail": f"Closing balance shows high variability (CV={cv:.2f}). "
                      f"Unpredictable liquidity pattern.",
            "Action": "Smooth outflow scheduling. Improve cash flow forecasting cadence."
        })

    # 5. Outflow spike
    if len(df) >= 2:
        outflow_mean = df["Cash_Outflow"].mean()
        outflow_std = df["Cash_Outflow"].std()
        spikes = df[df["Cash_Outflow"] > outflow_mean + 2 * outflow_std]
        if not spikes.empty:
            spike_dates = spikes["Date"].dt.strftime("%d %b %Y").tolist()
            risks.append({
                "Risk Type": "Outflow Spike Detected",
                "Severity": "🟠 Medium",
                "Detail": f"Unusually high outflows on: {', '.join(spike_dates[:3])}.",
                "Action": "Verify if spikes are one-time (CapEx, loan) or recurring."
            })

    # 6. No risks found
    if not risks:
        risks.append({
            "Risk Type": "No Critical Risks",
            "Severity": "🟢 Clear",
            "Detail": "Cash flow appears stable within the forecast horizon.",
            "Action": "Maintain current collection and payment practices."
        })

    return risks


# ─────────────────────────────────────────────
# AI COMMENTARY VIA GROQ
# ─────────────────────────────────────────────

def build_context_summary(
    kpis: dict,
    risks: List[Dict],
    forecast_df: pd.DataFrame,
    scenario_label: str = "Base Case",
) -> str:
    """Build a concise context string to send to the AI model."""
    risk_lines = "\n".join(
        [f"- {r['Risk Type']} ({r['Severity']}): {r['Detail']}" for r in risks]
    )

    forecast_end_balance = forecast_df["Forecast_Balance"].iloc[-1]
    forecast_start_balance = forecast_df["Forecast_Balance"].iloc[0]
    trend = "improving" if forecast_end_balance > forecast_start_balance else "declining"

    context = f"""
You are a senior FP&A analyst. Provide a concise, professional cash flow commentary.

CASH FLOW SUMMARY:
- Total Inflow: ₹{kpis['total_inflow']:,.0f}
- Total Outflow: ₹{kpis['total_outflow']:,.0f}
- Net Position: ₹{kpis['net_position']:,.0f}
- Latest Closing Balance: ₹{kpis['latest_balance']:,.0f}
- Min Balance in Period: ₹{kpis['min_balance']:,.0f}
- Inflow/Outflow Ratio: {kpis['inflow_outflow_ratio']}
- Negative Cash Flow Periods: {kpis['negative_periods']} of {kpis['total_periods']}

FORECAST ({scenario_label}):
- Balance trend is {trend} over the forecast horizon.
- Forecast end balance: ₹{forecast_end_balance:,.0f}

RISK ALERTS DETECTED:
{risk_lines}

Write a 5–7 sentence executive cash flow commentary covering:
1. Overall liquidity health
2. Key risks and what's driving them
3. Forecast outlook
4. Two specific recommended actions for the finance team

Be specific, professional, and concise. Use Indian Rupee (₹) formatting.
"""
    return context.strip()


def generate_ai_commentary(
    kpis: dict,
    risks: List[Dict],
    forecast_df: pd.DataFrame,
    groq_api_key: str,
    scenario_label: str = "Base Case",
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Call Groq API to generate AI finance commentary.
    Falls back to rule-based commentary if API call fails.
    """
    try:
        from groq import Groq

        client = Groq(api_key=groq_api_key)
        prompt = build_context_summary(kpis, risks, forecast_df, scenario_label)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior FP&A analyst providing clear, actionable cash flow insights."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.4,
        )

        return response.choices[0].message.content.strip()

    except ImportError:
        return _fallback_commentary(kpis, risks, forecast_df)
    except Exception as e:
        return f"⚠️ AI commentary unavailable: {str(e)}\n\n" + _fallback_commentary(kpis, risks, forecast_df)


def _fallback_commentary(kpis: dict, risks: List[Dict], forecast_df: pd.DataFrame) -> str:
    """Rule-based fallback commentary when Groq is unavailable."""
    trend = "upward" if forecast_df["Forecast_Balance"].iloc[-1] > forecast_df["Forecast_Balance"].iloc[0] else "downward"
    ratio = kpis.get("inflow_outflow_ratio", 1.0)
    neg = kpis.get("negative_periods", 0)
    total = kpis.get("total_periods", 1)
    neg_pct = round((neg / total) * 100)

    high_risks = [r for r in risks if "High" in r.get("Severity", "")]

    commentary = f"""
**Cash Flow Commentary (Auto-Generated)**

The business recorded total inflows of ₹{kpis['total_inflow']:,.0f} against outflows of ₹{kpis['total_outflow']:,.0f}, 
yielding an inflow-to-outflow ratio of {ratio}. Net cash flow turned negative in {neg_pct}% of periods, 
indicating intermittent liquidity pressure.

The forecast projects a {trend} balance trajectory. {'Immediate attention is required as high-severity risks have been flagged.' if high_risks else 'No critical risks are currently flagged.'}

**Recommended Actions:**
1. Accelerate receivables collection to reduce cash conversion cycle.
2. Renegotiate vendor payment terms to smooth outflow peaks.
""".strip()

    return commentary