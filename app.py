"""
app.py
AI-Powered Cash Flow Forecasting and Risk Alert System
Built with Streamlit | CMA Uma Bhargavi | FP&A Portfolio Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import load_file, get_file_extension
from preprocessing import clean_data, validate_columns, get_summary_kpis, get_category_summary
from forecasting import run_forecast
from scenarios import generate_scenarios
from insights import detect_risks, generate_ai_commentary
from utils import format_inr, export_to_csv, export_to_excel, get_risk_color

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CashFlow AI | FP&A Forecasting Tool",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; font-family: 'Inter', sans-serif; }

    .kpi-card {
        background: linear-gradient(135deg, #1e2130 0%, #252840 100%);
        border: 1px solid #2d3250;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .kpi-label {
        color: #8892b0;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .kpi-value {
        color: #e6f1ff;
        font-size: 24px;
        font-weight: 700;
    }
    .kpi-sub {
        color: #64ffda;
        font-size: 12px;
        margin-top: 4px;
    }

    .risk-card {
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        border-left: 4px solid;
    }
    .section-header {
        color: #ccd6f6;
        font-size: 18px;
        font-weight: 600;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid #2d3250;
    }
    .ai-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 24px;
        color: #ccd6f6;
        line-height: 1.7;
        font-size: 15px;
    }
    .tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="padding: 24px 0 12px 0;">
    <h1 style="color:#64ffda; font-size:32px; margin:0; font-weight:700;">
        💰 CashFlow AI
    </h1>
    <p style="color:#8892b0; font-size:15px; margin-top:6px;">
        AI-Powered Cash Flow Forecasting · Risk Detection · Scenario Analysis
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # Groq API key
    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com"
    )

    st.markdown("---")
    st.markdown("### 📈 Forecast Settings")

    forecast_method = st.selectbox(
        "Forecast Method",
        ["Linear Regression", "Moving Average", "Prophet"],
        help="Prophet requires: pip install prophet"
    )

    forecast_periods = st.slider("Forecast Periods", min_value=4, max_value=24, value=8, step=2)

    risk_threshold = st.number_input(
        "Risk Threshold (₹)",
        min_value=0,
        value=300000,
        step=50000,
        format="%d",
        help="Alert fires when forecast balance drops below this level"
    )

    st.markdown("---")
    st.markdown("### 🎛️ Scenario Assumptions")

    sales_growth = st.slider("Sales Growth (%)", -20, 30, 0)
    expense_growth = st.slider("Expense Growth (%)", -10, 30, 0)
    receivable_delay = st.slider("Receivable Delay (days)", 0, 60, 0, step=7)
    vendor_delay = st.slider("Vendor Payment Delay (days)", 0, 60, 0, step=7)

    st.markdown("---")
    st.caption("Built by Uma Bhargavi · CMA · FP&A Portfolio")

# ─────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────
st.markdown("## 📂 Upload Cash Flow Data")

upload_col, sample_col = st.columns([2, 1])

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Required columns: Date, Opening_Balance, Cash_Inflow, Cash_Outflow, Net_Cash_Flow, Closing_Balance"
    )

with sample_col:
    st.markdown("<br>", unsafe_allow_html=True)
    use_sample = st.button("📊 Load Sample Data", use_container_width=True)

# Load data
df_raw = None

if use_sample or (not uploaded_file and "df" not in st.session_state):
    sample_path = Path(__file__).parent / "data" / "sample_cashflow.csv"
    if sample_path.exists():
        df_raw = pd.read_csv(sample_path)
        st.success("✅ Sample dataset loaded (48 weekly periods, Jan–Dec 2024)")
    else:
        st.error("Sample file not found. Please upload your own data.")

elif uploaded_file:
    ext = get_file_extension(uploaded_file.name)
    try:
        df_raw = load_file(uploaded_file, ext)
        st.success(f"✅ File loaded: {uploaded_file.name} ({len(df_raw)} rows)")
    except Exception as e:
        st.error(f"❌ {e}")

# ─────────────────────────────────────────────
# MAIN ANALYSIS (only if data is loaded)
# ─────────────────────────────────────────────
if df_raw is not None:

    # Validate columns
    is_valid, missing_cols = validate_columns(df_raw)
    if not is_valid:
        st.error(f"❌ Missing required columns: {missing_cols}")
        st.info("Required: Date, Opening_Balance, Cash_Inflow, Cash_Outflow, Net_Cash_Flow, Closing_Balance")
        st.stop()

    # Clean data
    df = clean_data(df_raw)
    kpis = get_summary_kpis(df)

    # ─── PREVIEW ───
    with st.expander("🔍 Data Preview", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)
        st.caption(f"Showing first 20 of {len(df)} rows · {df['Date'].min().date()} to {df['Date'].max().date()}")

    st.markdown("---")

    # ─────────────────────────────────────────────
    # SECTION 1: SUMMARY KPIs
    # ─────────────────────────────────────────────
    st.markdown("## 📊 Summary KPIs")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpi_data = [
        (k1, "Total Inflow", format_inr(kpis["total_inflow"]), ""),
        (k2, "Total Outflow", format_inr(kpis["total_outflow"]), ""),
        (k3, "Net Position", format_inr(kpis["net_position"]),
         "▲ Positive" if kpis["net_position"] >= 0 else "▼ Negative"),
        (k4, "Latest Balance", format_inr(kpis["latest_balance"]), ""),
        (k5, "Min Balance", format_inr(kpis["min_balance"]), "Watch this"),
        (k6, "I/O Ratio", str(kpis["inflow_outflow_ratio"]),
         "Healthy" if (kpis["inflow_outflow_ratio"] or 0) >= 1 else "Pressure"),
    ]

    for col, label, value, sub in kpi_data:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # SECTION 2: CASH FLOW TREND CHARTS
    # ─────────────────────────────────────────────
    st.markdown("## 📈 Cash Flow Trends")

    tab1, tab2, tab3 = st.tabs(["Balance Trend", "Inflow vs Outflow", "Category Breakdown"])

    with tab1:
        fig_balance = go.Figure()
        fig_balance.add_trace(go.Scatter(
            x=df["Date"], y=df["Closing_Balance"],
            mode="lines+markers",
            name="Closing Balance",
            line=dict(color="#64ffda", width=2),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(100,255,218,0.08)"
        ))
        fig_balance.add_hline(
            y=risk_threshold,
            line_dash="dash", line_color="#FF4B4B",
            annotation_text=f"Risk Threshold ₹{risk_threshold:,.0f}",
            annotation_position="top right"
        )
        fig_balance.update_layout(
            template="plotly_dark",
            plot_bgcolor="#0f1117",
            paper_bgcolor="#0f1117",
            height=380,
            xaxis_title="Date",
            yaxis_title="Balance (₹)",
            showlegend=True,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_balance, use_container_width=True)

    with tab2:
        fig_iovo = go.Figure()
        fig_iovo.add_trace(go.Bar(
            x=df["Date"], y=df["Cash_Inflow"],
            name="Inflow", marker_color="#64ffda", opacity=0.85
        ))
        fig_iovo.add_trace(go.Bar(
            x=df["Date"], y=-df["Cash_Outflow"],
            name="Outflow", marker_color="#FF4B4B", opacity=0.85
        ))
        fig_iovo.add_trace(go.Scatter(
            x=df["Date"], y=df["Net_Cash_Flow"],
            name="Net Cash Flow",
            mode="lines",
            line=dict(color="#FFD700", width=2)
        ))
        fig_iovo.update_layout(
            template="plotly_dark",
            plot_bgcolor="#0f1117",
            paper_bgcolor="#0f1117",
            barmode="relative",
            height=380,
            xaxis_title="Date",
            yaxis_title="Amount (₹)",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_iovo, use_container_width=True)

    with tab3:
        cat_df = get_category_summary(df)
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df.head(10),
                x="Category",
                y=["Total_Inflow", "Total_Outflow"],
                barmode="group",
                color_discrete_sequence=["#64ffda", "#FF4B4B"],
                template="plotly_dark",
            )
            fig_cat.update_layout(
                plot_bgcolor="#0f1117",
                paper_bgcolor="#0f1117",
                height=380,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No 'Category' column found in data.")

    st.markdown("---")

    # ─────────────────────────────────────────────
    # SECTION 3: FORECAST + SCENARIO CHART
    # ─────────────────────────────────────────────
    st.markdown("## 🔮 Forecast & Scenario Analysis")

    with st.spinner("Running forecast model..."):
        try:
            forecast_result = run_forecast(df, method=forecast_method, periods=forecast_periods)
            if isinstance(forecast_result, tuple):
                forecast_df, fitted_df = forecast_result
            else:
                forecast_df, fitted_df = forecast_result, None

            # Generate scenarios
            scenarios = generate_scenarios(
                base_forecast_df=forecast_df,
                sales_growth_pct=sales_growth,
                receivable_delay_days=receivable_delay,
                expense_growth_pct=expense_growth,
                vendor_delay_days=vendor_delay,
                avg_inflow=kpis["avg_inflow"],
                avg_outflow=kpis["avg_outflow"],
            )

            fig_fc = go.Figure()

            # Actuals
            fig_fc.add_trace(go.Scatter(
                x=df["Date"], y=df["Closing_Balance"],
                name="Actual Balance",
                mode="lines",
                line=dict(color="#64ffda", width=2),
            ))

            # Scenario lines
            colors = {
                "Best Case": "#00C49F",
                "Base Case": "#FFD700",
                "Worst Case": "#FF4B4B",
            }
            dashes = {
                "Best Case": "dot",
                "Base Case": "dash",
                "Worst Case": "longdash",
            }

            for label, sc_df in scenarios.items():
                fig_fc.add_trace(go.Scatter(
                    x=sc_df["Date"], y=sc_df["Forecast_Balance"],
                    name=label,
                    mode="lines+markers",
                    line=dict(color=colors[label], width=2, dash=dashes[label]),
                    marker=dict(size=5),
                ))

            # Risk threshold line
            fig_fc.add_hline(
                y=risk_threshold,
                line_dash="dash", line_color="#FF4B4B",
                annotation_text=f"Risk Threshold",
                annotation_position="top left"
            )

            fig_fc.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0f1117",
                paper_bgcolor="#0f1117",
                height=420,
                xaxis_title="Date",
                yaxis_title="Balance (₹)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # Scenario summary table
            st.markdown("#### Scenario End Balances")
            sc_summary = pd.DataFrame([
                {
                    "Scenario": label,
                    "Start Balance": format_inr(sc_df["Forecast_Balance"].iloc[0]),
                    "End Balance": format_inr(sc_df["Forecast_Balance"].iloc[-1]),
                    "Change": format_inr(sc_df["Forecast_Balance"].iloc[-1] - sc_df["Forecast_Balance"].iloc[0]),
                }
                for label, sc_df in scenarios.items()
            ])
            st.dataframe(sc_summary, use_container_width=True, hide_index=True)

            # Download forecast
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "⬇️ Download Forecast CSV",
                    data=export_to_csv(scenarios["Base Case"]),
                    file_name="cashflow_forecast.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl_col2:
                excel_bytes = export_to_excel(df, scenarios["Base Case"])
                st.download_button(
                    "⬇️ Download Full Report (Excel)",
                    data=excel_bytes,
                    file_name="cashflow_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

        except Exception as e:
            st.error(f"Forecast error: {e}")
            forecast_df = None
            scenarios = {}

    st.markdown("---")

    # ─────────────────────────────────────────────
    # SECTION 4: RISK ALERTS + AI INSIGHTS
    # ─────────────────────────────────────────────
    st.markdown("## 🚨 Risk Alerts & AI Insights")

    risk_col, ai_col = st.columns([1, 1])

    with risk_col:
        st.markdown('<p class="section-header">⚠️ Risk Alerts</p>', unsafe_allow_html=True)

        if forecast_df is not None:
            risks = detect_risks(df, forecast_df, threshold=risk_threshold)
            risks_df = pd.DataFrame(risks)

            for risk in risks:
                color = get_risk_color(risk["Severity"])
                st.markdown(f"""
                <div class="risk-card" style="background: rgba(255,255,255,0.03); border-left-color: {color};">
                    <div style="display:flex; align-items:center; margin-bottom:6px;">
                        <span style="color:{color}; font-weight:700; font-size:14px;">{risk['Risk Type']}</span>
                        <span style="margin-left:10px; color:#8892b0; font-size:12px;">{risk['Severity']}</span>
                    </div>
                    <div style="color:#ccd6f6; font-size:13px; margin-bottom:6px;">{risk['Detail']}</div>
                    <div style="color:#64ffda; font-size:12px;">💡 {risk['Action']}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Run forecast to detect risks.")
            risks = []
            risks_df = pd.DataFrame()

    with ai_col:
        st.markdown('<p class="section-header">🤖 AI Finance Commentary</p>', unsafe_allow_html=True)

        if forecast_df is not None:
            if groq_key:
                with st.spinner("Generating AI commentary..."):
                    commentary = generate_ai_commentary(
                        kpis=kpis,
                        risks=risks,
                        forecast_df=scenarios.get("Base Case", forecast_df),
                        groq_api_key=groq_key,
                        scenario_label="Base Case",
                    )
                st.markdown(f'<div class="ai-box">{commentary}</div>', unsafe_allow_html=True)
            else:
                st.info("🔑 Enter your Groq API key in the sidebar to generate AI commentary.")
                # Show fallback commentary
                from insights import _fallback_commentary
                fallback = _fallback_commentary(kpis, risks, scenarios.get("Base Case", forecast_df))
                st.markdown(f'<div class="ai-box">{fallback}</div>', unsafe_allow_html=True)
        else:
            st.info("Forecast required for AI commentary.")

    st.markdown("---")

    # ─── FOOTER ───
    st.markdown("""
    <div style="text-align:center; color:#4a5568; font-size:13px; padding: 16px 0;">
        CashFlow AI · Built by Uma Bhargavi · CMA | FP&A | Finance Analytics Portfolio<br>
        Stack: Python · Streamlit · Plotly · scikit-learn · Groq API
    </div>
    """, unsafe_allow_html=True)

else:
    # Landing state
    st.markdown("""
    <div style="text-align:center; padding: 60px 0; color: #8892b0;">
        <div style="font-size: 64px; margin-bottom: 20px;">💰</div>
        <h3 style="color: #ccd6f6;">Upload your cash flow data to begin</h3>
        <p>Supports CSV and Excel · Or click "Load Sample Data" to explore</p>
    </div>
    """, unsafe_allow_html=True)