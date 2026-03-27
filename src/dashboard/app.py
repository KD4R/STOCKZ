# src/dashboard/app.py — Streamlit Dashboard for ML Stock Predictor

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "output")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #0a0e1a;
  --surface: #111827;
  --surface2: #1a2235;
  --border: #1e2d45;
  --accent: #00d4ff;
  --accent2: #7c3aed;
  --green: #10b981;
  --red: #ef4444;
  --yellow: #f59e0b;
  --text: #e2e8f0;
  --muted: #64748b;
}

html, body, [class*="css"] {
  font-family: 'Space Grotesk', sans-serif;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

.stApp { background-color: var(--bg) !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
}

/* Metric cards */
.metric-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  text-align: center;
  position: relative;
  overflow: hidden;
  transition: border-color 0.2s;
}
.metric-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
}
.metric-card:hover { border-color: var(--accent); }
.metric-value {
  font-size: 2rem;
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
  line-height: 1;
  margin-bottom: 6px;
}
.metric-label {
  font-size: 0.75rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--muted);
}
.metric-up   { color: var(--green); }
.metric-down { color: var(--red); }
.metric-neu  { color: var(--accent); }

/* Section headers */
.section-header {
  font-size: 1.1rem;
  font-weight: 600;
  color: var(--text);
  padding: 12px 0 8px 0;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
}

/* Signal badge */
.signal-badge {
  display: inline-block;
  padding: 6px 16px;
  border-radius: 20px;
  font-weight: 600;
  font-size: 0.85rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
.signal-buy  { background: rgba(16,185,129,0.15); color: var(--green); border: 1px solid var(--green); }
.signal-sell { background: rgba(239,68,68,0.15);  color: var(--red);   border: 1px solid var(--red);   }
.signal-hold { background: rgba(245,158,11,0.15); color: var(--yellow); border: 1px solid var(--yellow); }

/* Model comparison table */
.model-row { padding: 10px 0; border-bottom: 1px solid var(--border); }

/* Stale warning */
.stale-warning {
  background: rgba(245,158,11,0.1);
  border: 1px solid var(--yellow);
  border-radius: 8px;
  padding: 10px 16px;
  font-size: 0.85rem;
  color: var(--yellow);
  margin-bottom: 12px;
}

/* Override streamlit button */
.stButton > button {
  background: linear-gradient(135deg, var(--accent2), var(--accent)) !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: 'Space Grotesk', sans-serif !important;
  font-weight: 600 !important;
  padding: 10px 24px !important;
  transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Plotly chart bg */
.js-plotly-plot { border-radius: 12px !important; }

/* Progress bar color */
.stProgress > div > div { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def fmt_pct(v, plus=True):
    s = f"{v:+.2f}%" if plus else f"{v:.2f}%"
    return s

def color_class(v, invert=False):
    if invert:
        return "metric-up" if v <= 0 else "metric-down"
    return "metric-up" if v >= 0 else "metric-down"

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Space Grotesk', color='#94a3b8', size=12),
    xaxis=dict(gridcolor='#1e2d45', zerolinecolor='#1e2d45', showgrid=True),
    yaxis=dict(gridcolor='#1e2d45', zerolinecolor='#1e2d45', showgrid=True),
    margin=dict(l=0, r=0, t=30, b=0),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8')),
)


# ─── Run Pipeline ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def cached_pipeline(ticker: str):
    """Run full pipeline and cache results."""
    import pipeline as pl
    return pl.run_pipeline(ticker)


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='padding:8px 0 20px 0'>
      <span style='font-size:1.5rem;font-weight:700;background:linear-gradient(90deg,#00d4ff,#7c3aed);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent'>📈 ML Stock Predictor</span>
      <div style='font-size:0.75rem;color:#64748b;margin-top:4px'>Powered by ML + Technical Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    import config
    ticker = st.selectbox("Select Ticker", config.TICKERS, index=0)
    custom = st.text_input("Or enter custom ticker", placeholder="e.g. AMD, META, SPY")
    if custom.strip():
        ticker = custom.strip().upper()

    run_btn = st.button("🚀 Run Pipeline", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem;color:#475569'>
    <b style='color:#94a3b8'>Pipeline Steps</b><br><br>
    ① Download OHLCV data<br>
    ② Clean & validate<br>
    ③ Build 40+ features<br>
    ④ Train RF / GB / XGB<br>
    ⑤ Select best model<br>
    ⑥ Run backtest<br>
    ⑦ Compute metrics<br>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<div style='font-size:0.7rem;color:#334155'>Data: {config.START_DATE} → today<br>"
                f"Initial capital: ${config.INITIAL_CAPITAL:,}<br>"
                f"Transaction cost: {config.TRANSACTION_COST*100:.1f}%</div>",
                unsafe_allow_html=True)


# ─── Main ─────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:24px'>
  <div>
    <h1 style='margin:0;font-size:2rem;font-weight:700'>{ticker} · ML Prediction Dashboard</h1>
    <p style='margin:4px 0 0 0;color:#64748b;font-size:0.9rem'>
      Machine learning-powered stock analysis and backtesting
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

# Check for cached results
has_results = False
pipeline_data = None

if run_btn:
    cached_pipeline.clear()
    progress_bar = st.progress(0)
    status = st.empty()
    steps = [
        (15, "📥 Downloading OHLCV data from Yahoo Finance..."),
        (30, "🧹 Cleaning and validating dataset..."),
        (50, "⚙️ Engineering 40+ technical features..."),
        (70, "🤖 Training RandomForest, GradientBoosting, XGBoost..."),
        (85, "📊 Running trading backtest..."),
        (95, "📐 Calculating performance metrics..."),
        (100, "✅ Pipeline complete!"),
    ]
    try:
        for pct, msg in steps[:-1]:
            status.info(msg)
            progress_bar.progress(pct)
            time.sleep(0.2)

        pipeline_data = cached_pipeline(ticker)
        progress_bar.progress(100)
        status.success("✅ Pipeline complete!")
        time.sleep(0.5)
        progress_bar.empty()
        status.empty()
        has_results = True
    except Exception as e:
        status.error(f"Pipeline failed: {e}")
        st.stop()
else:
    # Try to load from files
    if os.path.exists(os.path.join(OUT_DIR, "final_metrics.json")):
        try:
            pipeline_data = cached_pipeline(ticker)
            has_results = True
        except Exception:
            pass

if not has_results or pipeline_data is None:
    st.info("👈 Select a ticker and click **Run Pipeline** to start the analysis.")
    st.markdown("""
    <div style='margin-top:40px;text-align:center;color:#334155'>
      <div style='font-size:4rem'>📊</div>
      <div style='font-size:1.1rem;margin-top:8px'>No results yet</div>
      <div style='font-size:0.85rem;margin-top:4px'>Run the pipeline to see charts, signals and performance metrics</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─── Unpack results ───────────────────────────────────────────────────────────
df           = pipeline_data['df']
feat_cols    = pipeline_data['feat_cols']
results      = pipeline_data['results']
best_name    = pipeline_data['best_name']
best_result  = pipeline_data['best_result']
portfolio_df = pipeline_data['portfolio_df']
trades_df    = pipeline_data['trades_df']
benchmark    = pipeline_data['benchmark']
metrics      = pipeline_data['metrics']


# ─── Latest Signal ────────────────────────────────────────────────────────────
last_pred = best_result['y_pred'][-1]
last_prob = best_result['y_prob'][-1]
signal_label = "BUY" if last_pred == 1 else "SELL"
signal_css   = "signal-buy" if last_pred == 1 else "signal-sell"
signal_emoji = "🟢" if last_pred == 1 else "🔴"

col_sig, col_price, col_change = st.columns([2, 1, 1])
with col_sig:
    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:16px;padding:16px;
    background:#111827;border:1px solid #1e2d45;border-radius:12px;margin-bottom:20px'>
      <div>
        <div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:0.1em'>Latest Signal</div>
        <span class='signal-badge {signal_css}'>{signal_emoji} {signal_label}</span>
      </div>
      <div>
        <div style='font-size:0.75rem;color:#64748b'>Model Confidence</div>
        <div style='font-size:1.4rem;font-weight:700;font-family:JetBrains Mono,monospace;color:#00d4ff'>
          {last_prob*100:.1f}%
        </div>
      </div>
      <div>
        <div style='font-size:0.75rem;color:#64748b'>Best Model</div>
        <div style='font-size:1rem;font-weight:600;color:#e2e8f0'>{best_name}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_price:
    last_close = df['Close'].iloc[-1]
    prev_close = df['Close'].iloc[-2]
    daily_chg  = (last_close - prev_close) / prev_close * 100
    chg_color  = "#10b981" if daily_chg >= 0 else "#ef4444"
    st.markdown(f"""
    <div class='metric-card'>
      <div class='metric-value' style='color:{chg_color}'>${last_close:.2f}</div>
      <div class='metric-label'>Last Close</div>
      <div style='font-size:0.85rem;color:{chg_color};margin-top:4px'>{fmt_pct(daily_chg)}</div>
    </div>
    """, unsafe_allow_html=True)

with col_change:
    auc = best_result['metrics']['roc_auc']
    st.markdown(f"""
    <div class='metric-card'>
      <div class='metric-value metric-neu'>{auc:.3f}</div>
      <div class='metric-label'>Model AUC</div>
      <div style='font-size:0.85rem;color:#64748b;margin-top:4px'>ROC-AUC Score</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Performance Metrics Row ─────────────────────────────────────────────────
st.markdown("<div class='section-header'>📐 Backtest Performance</div>", unsafe_allow_html=True)

m_cols = st.columns(8)
metric_items = [
    ("Total Return",   f"{metrics['total_return_pct']:+.1f}%",  color_class(metrics['total_return_pct'])),
    ("vs Buy & Hold",  f"{metrics['alpha_pct']:+.1f}%",         color_class(metrics['alpha_pct'])),
    ("Annual Return",  f"{metrics['annual_return_pct']:+.1f}%", color_class(metrics['annual_return_pct'])),
    ("Sharpe Ratio",   f"{metrics['sharpe_ratio']:.2f}",        color_class(metrics['sharpe_ratio'])),
    ("Max Drawdown",   f"{metrics['max_drawdown_pct']:.1f}%",   color_class(metrics['max_drawdown_pct'], invert=True)),
    ("Win Rate",       f"{metrics['win_rate_pct']:.1f}%",       color_class(metrics['win_rate_pct'] - 50)),
    ("# Trades",       str(metrics['n_trades']),                 "metric-neu"),
    ("Final Capital",  f"${metrics['final_capital_usd']:,.0f}", color_class(metrics['total_return_pct'])),
]
for col, (label, val, css) in zip(m_cols, metric_items):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
          <div class='metric-value {css}'>{val}</div>
          <div class='metric-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)


# ─── Tab Layout ──────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Price & Signals",
    "💼 Portfolio Backtest",
    "🤖 Model Performance",
    "🔍 Feature Analysis",
    "📋 Trade Log"
])


# ─── Tab 1: Price Chart & Signals ────────────────────────────────────────────
with tab1:
    # Date range selector
    days_options = {"3M": 90, "6M": 180, "1Y": 365, "2Y": 730, "All": 9999}
    sel_range = st.radio("Time Range", list(days_options.keys()), index=2, horizontal=True)
    n_days = days_options[sel_range]
    chart_df = df.tail(n_days).copy()

    # Indicators overlay
    show_sma = st.checkbox("SMA 20/50/200", value=True)
    show_bb  = st.checkbox("Bollinger Bands", value=True)

    # Build OHLCV candlestick + indicators + volume
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("", "RSI", "Volume")
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=chart_df.index, open=chart_df['Open'], high=chart_df['High'],
        low=chart_df['Low'], close=chart_df['Close'],
        name="OHLCV",
        increasing_line_color='#10b981', decreasing_line_color='#ef4444',
        increasing_fillcolor='rgba(16,185,129,0.8)',
        decreasing_fillcolor='rgba(239,68,68,0.8)',
    ), row=1, col=1)

    if show_sma:
        colors = {'SMA_20': '#f59e0b', 'SMA_50': '#60a5fa', 'SMA_200': '#a78bfa'}
        for sma, color in colors.items():
            if sma in chart_df.columns:
                fig.add_trace(go.Scatter(
                    x=chart_df.index, y=chart_df[sma], name=sma,
                    line=dict(color=color, width=1.2, dash='solid'), opacity=0.8
                ), row=1, col=1)

    if show_bb and 'BB_upper' in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index, y=chart_df['BB_upper'], name='BB Upper',
            line=dict(color='#475569', width=1, dash='dash'), showlegend=False
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=chart_df.index, y=chart_df['BB_lower'], name='BB Lower',
            line=dict(color='#475569', width=1, dash='dash'),
            fill='tonexty', fillcolor='rgba(71,85,105,0.08)', showlegend=False
        ), row=1, col=1)

    # Buy/sell markers from test period
    if not trades_df.empty and 'type' in trades_df.columns:
        trades_in_range = trades_df[trades_df['date'].isin(chart_df.index)]
        buys  = trades_in_range[trades_in_range['type'] == 'BUY']
        sells = trades_in_range[trades_in_range['type'] == 'SELL']
        if not buys.empty:
            fig.add_trace(go.Scatter(
                x=buys['date'], y=buys['price'], mode='markers',
                name='Buy', marker=dict(symbol='triangle-up', size=14,
                color='#10b981', line=dict(color='white', width=1))
            ), row=1, col=1)
        if not sells.empty:
            fig.add_trace(go.Scatter(
                x=sells['date'], y=sells['price'], mode='markers',
                name='Sell', marker=dict(symbol='triangle-down', size=14,
                color='#ef4444', line=dict(color='white', width=1))
            ), row=1, col=1)

    # RSI
    if 'RSI' in chart_df.columns:
        rsi_colors = ['#10b981' if v < 30 else '#ef4444' if v > 70 else '#60a5fa'
                      for v in chart_df['RSI']]
        fig.add_trace(go.Scatter(
            x=chart_df.index, y=chart_df['RSI'], name='RSI',
            line=dict(color='#60a5fa', width=1.5), showlegend=False
        ), row=2, col=1)
        fig.add_hline(y=70, line=dict(color='#ef4444', width=1, dash='dot'), row=2, col=1)
        fig.add_hline(y=30, line=dict(color='#10b981', width=1, dash='dot'), row=2, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor='rgba(239,68,68,0.05)',
                      line_width=0, row=2, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor='rgba(16,185,129,0.05)',
                      line_width=0, row=2, col=1)

    # Volume
    vol_colors = ['#10b981' if c >= o else '#ef4444'
                  for c, o in zip(chart_df['Close'], chart_df['Open'])]
    fig.add_trace(go.Bar(
        x=chart_df.index, y=chart_df['Volume'], name='Volume',
        marker_color=vol_colors, opacity=0.7, showlegend=False
    ), row=3, col=1)
    if 'Volume_SMA' in chart_df.columns:
        fig.add_trace(go.Scatter(
            x=chart_df.index, y=chart_df['Volume_SMA'], name='Vol SMA',
            line=dict(color='#f59e0b', width=1.2), showlegend=False
        ), row=3, col=1)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=700,
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    fig.update_yaxes(gridcolor='#1e2d45', zerolinecolor='#1e2d45')
    st.plotly_chart(fig, use_container_width=True)

    # MACD
    if 'MACD' in chart_df.columns:
        st.markdown("<div class='section-header'>MACD</div>", unsafe_allow_html=True)
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=chart_df.index, y=chart_df['MACD'],
                                       name='MACD', line=dict(color='#60a5fa', width=1.5)))
        fig_macd.add_trace(go.Scatter(x=chart_df.index, y=chart_df['MACD_signal'],
                                       name='Signal', line=dict(color='#f59e0b', width=1.5)))
        hist_colors = ['#10b981' if v >= 0 else '#ef4444' for v in chart_df['MACD_hist']]
        fig_macd.add_trace(go.Bar(x=chart_df.index, y=chart_df['MACD_hist'],
                                   name='Histogram', marker_color=hist_colors, opacity=0.7))
        fig_macd.update_layout(**PLOTLY_LAYOUT, height=200)
        st.plotly_chart(fig_macd, use_container_width=True)


# ─── Tab 2: Portfolio Backtest ────────────────────────────────────────────────
with tab2:
    st.markdown("<div class='section-header'>💼 Portfolio Value vs Buy & Hold</div>",
                unsafe_allow_html=True)

    fig_port = go.Figure()
    fig_port.add_trace(go.Scatter(
        x=portfolio_df.index, y=portfolio_df['portfolio_value'],
        name='ML Strategy', line=dict(color='#00d4ff', width=2.5),
        fill='tozeroy', fillcolor='rgba(0,212,255,0.06)'
    ))
    fig_port.add_trace(go.Scatter(
        x=benchmark.index, y=benchmark.values,
        name='Buy & Hold', line=dict(color='#7c3aed', width=2, dash='dot'),
    ))
    fig_port.update_layout(**PLOTLY_LAYOUT, height=380,
                            yaxis_title="Portfolio Value ($)")
    st.plotly_chart(fig_port, use_container_width=True)

    # Drawdown chart
    pv = portfolio_df['portfolio_value']
    cummax = pv.cummax()
    drawdown = (pv - cummax) / cummax * 100

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=drawdown.index, y=drawdown.values,
        fill='tozeroy', fillcolor='rgba(239,68,68,0.15)',
        line=dict(color='#ef4444', width=1.5), name='Drawdown %'
    ))
    fig_dd.update_layout(**PLOTLY_LAYOUT, height=220,
                          yaxis_title="Drawdown (%)")
    st.markdown("<div class='section-header'>📉 Drawdown</div>", unsafe_allow_html=True)
    st.plotly_chart(fig_dd, use_container_width=True)

    # Monthly returns heatmap
    st.markdown("<div class='section-header'>📅 Monthly Returns</div>", unsafe_allow_html=True)
    monthly = portfolio_df['portfolio_value'].resample('ME').last().pct_change() * 100
    monthly_df = monthly.to_frame('return')
    monthly_df['year']  = monthly_df.index.year
    monthly_df['month'] = monthly_df.index.month
    pivot = monthly_df.pivot_table(values='return', index='year', columns='month', aggfunc='sum')
    pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

    fig_heat = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[[0,'#ef4444'],[0.5,'#1e2d45'],[1,'#10b981']],
        zmid=0,
        text=np.round(pivot.values, 1),
        texttemplate="%{text}%",
        textfont=dict(size=10),
        showscale=True,
        colorbar=dict(tickfont=dict(color='#94a3b8'))
    ))
    fig_heat.update_layout(**PLOTLY_LAYOUT, height=280)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Key metrics table
    st.markdown("<div class='section-header'>📊 Detailed Metrics</div>", unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown("**Returns**")
        st.dataframe(pd.DataFrame({
            'Metric': ['Total Return', 'Buy & Hold', 'Alpha', 'Annual Return'],
            'Value': [f"{metrics['total_return_pct']:+.2f}%",
                      f"{metrics['benchmark_return_pct']:+.2f}%",
                      f"{metrics['alpha_pct']:+.2f}%",
                      f"{metrics['annual_return_pct']:+.2f}%"]
        }), hide_index=True, use_container_width=True)
    with mc2:
        st.markdown("**Risk**")
        st.dataframe(pd.DataFrame({
            'Metric': ['Sharpe', 'Sortino', 'Calmar', 'Max Drawdown'],
            'Value': [f"{metrics['sharpe_ratio']:.3f}",
                      f"{metrics['sortino_ratio']:.3f}",
                      f"{metrics['calmar_ratio']:.3f}",
                      f"{metrics['max_drawdown_pct']:.2f}%"]
        }), hide_index=True, use_container_width=True)
    with mc3:
        st.markdown("**Trading**")
        st.dataframe(pd.DataFrame({
            'Metric': ['# Trades', 'Win Rate', 'Avg Win', 'Avg Loss', 'Profit Factor'],
            'Value': [str(metrics['n_trades']),
                      f"{metrics['win_rate_pct']:.1f}%",
                      f"${metrics['avg_win_usd']:,.0f}",
                      f"${metrics['avg_loss_usd']:,.0f}",
                      f"{metrics['profit_factor']:.2f}"]
        }), hide_index=True, use_container_width=True)


# ─── Tab 3: Model Performance ─────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>🤖 Model Comparison</div>", unsafe_allow_html=True)

    # Metrics table
    model_rows = []
    for name, res in results.items():
        row = {'Model': name, **res['metrics']}
        row['Best'] = '⭐' if name == best_name else ''
        model_rows.append(row)
    model_df = pd.DataFrame(model_rows)
    model_df = model_df[['Model', 'Best', 'accuracy', 'precision', 'recall',
                          'f1', 'roc_auc', 'cv_auc_mean', 'cv_auc_std']]
    st.dataframe(model_df, hide_index=True, use_container_width=True)

    # Radar chart
    cats = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    fig_radar = go.Figure()
    colors_radar = {'RandomForest': '#00d4ff', 'GradientBoosting': '#f59e0b', 'XGBoost': '#a78bfa'}
    for name, res in results.items():
        m = res['metrics']
        vals = [m['accuracy'], m['precision'], m['recall'], m['f1'], m['roc_auc']]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=cats+[cats[0]], fill='toself', name=name,
            line=dict(color=colors_radar.get(name, '#60a5fa'), width=2),
            fillcolor=colors_radar.get(name, '#60a5fa').replace(')', ',0.1)').replace('rgb', 'rgba')
        ))
    fig_radar.update_layout(
        **PLOTLY_LAYOUT,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                            gridcolor='#1e2d45', linecolor='#1e2d45',
                            tickfont=dict(color='#64748b')),
            angularaxis=dict(gridcolor='#1e2d45', linecolor='#1e2d45',
                             tickfont=dict(color='#94a3b8')),
            bgcolor='rgba(0,0,0,0)'
        ),
        height=400,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Prediction probability distribution
    st.markdown("<div class='section-header'>📊 Prediction Confidence Distribution</div>",
                unsafe_allow_html=True)
    fig_dist = go.Figure()
    for name, res in results.items():
        probs = res['y_prob']
        fig_dist.add_trace(go.Histogram(
            x=probs, name=name, opacity=0.7, nbinsx=40,
            marker_color=colors_radar.get(name, '#60a5fa')
        ))
    fig_dist.update_layout(**PLOTLY_LAYOUT, height=280, barmode='overlay',
                            xaxis_title='Predicted Probability (Upward Move)',
                            yaxis_title='Count')
    st.plotly_chart(fig_dist, use_container_width=True)


# ─── Tab 4: Feature Analysis ──────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-header'>🔍 Feature Importance</div>",
                unsafe_allow_html=True)

    fi_path = os.path.join(OUT_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        fi_df = pd.read_csv(fi_path).head(30)
        fig_fi = go.Figure(go.Bar(
            x=fi_df['importance'], y=fi_df['feature'], orientation='h',
            marker=dict(
                color=fi_df['importance'],
                colorscale=[[0, '#1e2d45'], [0.5, '#7c3aed'], [1, '#00d4ff']],
                showscale=False
            )
        ))
        fig_fi.update_layout(**PLOTLY_LAYOUT, height=700,
                              xaxis_title='Importance', yaxis_autorange='reversed')
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Feature importance not available for this model type.")

    # Correlation heatmap of top features
    st.markdown("<div class='section-header'>🔗 Feature Correlation Matrix (Top 15)</div>",
                unsafe_allow_html=True)
    if os.path.exists(fi_path):
        top_feats = pd.read_csv(fi_path).head(15)['feature'].tolist()
        corr = df[top_feats].corr()
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale=[[0,'#ef4444'],[0.5,'#1e2d45'],[1,'#10b981']],
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9),
            colorbar=dict(tickfont=dict(color='#94a3b8'))
        ))
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=500)
        st.plotly_chart(fig_corr, use_container_width=True)


# ─── Tab 5: Trade Log ─────────────────────────────────────────────────────────
with tab5:
    st.markdown("<div class='section-header'>📋 Trade Log</div>", unsafe_allow_html=True)

    if not trades_df.empty:
        completed = trades_df[trades_df['type'] == 'SELL'].copy() if 'pnl' in trades_df.columns else pd.DataFrame()

        if not completed.empty:
            # PnL over time
            fig_pnl = go.Figure()
            completed_sorted = completed.sort_values('date')
            cum_pnl = completed_sorted['pnl'].cumsum()
            colors_pnl = ['#10b981' if v >= 0 else '#ef4444' for v in completed_sorted['pnl']]
            fig_pnl.add_trace(go.Bar(
                x=completed_sorted['date'], y=completed_sorted['pnl'],
                name='Trade P&L', marker_color=colors_pnl, opacity=0.8
            ))
            fig_pnl.add_trace(go.Scatter(
                x=completed_sorted['date'], y=cum_pnl,
                name='Cumulative P&L', line=dict(color='#00d4ff', width=2),
                yaxis='y2'
            ))
            fig_pnl.update_layout(
                **PLOTLY_LAYOUT, height=300,
                yaxis=dict(title="Trade P&L ($)", gridcolor='#1e2d45'),
                yaxis2=dict(title="Cumulative P&L ($)", overlaying='y', side='right',
                            gridcolor='#1e2d45')
            )
            st.plotly_chart(fig_pnl, use_container_width=True)

        # Full trade table
        display_trades = trades_df.copy()
        if 'pnl' in display_trades.columns:
            display_trades['pnl'] = display_trades['pnl'].apply(
                lambda x: f"${x:+,.2f}" if pd.notna(x) else "—")
        if 'return_pct' in display_trades.columns:
            display_trades['return_pct'] = display_trades['return_pct'].apply(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
        display_trades['price'] = display_trades['price'].apply(lambda x: f"${x:.2f}")
        display_trades['shares'] = display_trades['shares'].apply(lambda x: f"{x:.4f}")
        st.dataframe(display_trades, use_container_width=True, hide_index=True)
    else:
        st.info("No trades were executed during the backtest period.")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:60px;padding:20px 0;border-top:1px solid #1e2d45;
text-align:center;color:#334155;font-size:0.75rem'>
  ML Stock Predictor · Built with Streamlit, scikit-learn, XGBoost & Plotly ·
  <span style='color:#475569'>⚠️ For educational purposes only — not financial advice</span>
</div>
""", unsafe_allow_html=True)
