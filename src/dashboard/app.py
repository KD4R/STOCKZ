# src/dashboard/app.py — Streamlit Dashboard for ML Stock Predictor (SVG Update)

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

# ─── Custom CSS & Vector Icons ──────────────────────────────────────────────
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
  gap: 12px;
}

/* Signal badge */
.signal-badge {
  display: flex;
  align-items: center;
  gap: 6px;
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

/* SVG Icon Styling */
.vector-icon {
  width: 18px;
  height: 18px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
</style>
""", unsafe_allow_html=True)

# ─── Vector Asset Library ───────────────────────────────────────────────────
ICONS = {
    "chart": '<svg class="vector-icon" viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    "layers": '<svg class="vector-icon" viewBox="0 0 24 24"><path d="m12 2 9 4.91L12 11.82 3 6.91 12 2Z"/><path d="m3 11.91 9 4.91 9-4.91"/><path d="m3 16.91 9 4.91 9-4.91"/></svg>',
    "cpu": '<svg class="vector-icon" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 9h6v6H9z"/><path d="M15 2v2"/><path d="M9 2v2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M15 20v2"/><path d="M9 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/></svg>',
    "search": '<svg class="vector-icon" viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "list": '<svg class="vector-icon" viewBox="0 0 24 24"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>',
    "check": '<svg class="vector-icon" viewBox="0 0 24 24" style="width:40px;height:40px;color:#10b981"><polyline points="20 6 9 17 4 12"/></svg>',
    "play": '<svg class="vector-icon" style="margin-right:8px;vertical-align:middle" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"/></svg>',
    "briefcase": '<svg class="vector-icon" viewBox="0 0 24 24"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
    "arrow_up": '<svg class="vector-icon" viewBox="0 0 24 24" style="width:14px;height:14px"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg>',
    "arrow_down": '<svg class="vector-icon" viewBox="0 0 24 24" style="width:14px;height:14px"><path d="m19 12-7 7-7-7"/><path d="M12 5v14"/></svg>'
}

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

@st.cache_resource(show_spinner=False)
def cached_pipeline(ticker: str):
    import pipeline as pl
    return pl.run_pipeline(ticker)

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"""
    <div style='padding:8px 0 20px 0'>
      <div style='display:flex;align-items:center;gap:10px'>
        <div style='color:#00d4ff'>{ICONS['chart'].replace('18px', '28px')}</div>
        <span style='font-size:1.5rem;font-weight:700;background:linear-gradient(90deg,#00d4ff,#7c3aed);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent'>ML Predictor</span>
      </div>
      <div style='font-size:0.75rem;color:#64748b;margin-top:4px'>Powered by ML + Technical Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    import config
    ticker = st.selectbox("Select Ticker", config.TICKERS, index=0)
    custom = st.text_input("Or enter custom ticker", placeholder="e.g. AMD, META, SPY")
    if custom.strip():
        ticker = custom.strip().upper()

    run_btn = st.button(" Run Pipeline", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem;color:#475569'>
    <b style='color:#94a3b8'>Pipeline Steps</b><br><br>
    1. Download OHLCV data<br>
    2. Clean & validate<br>
    3. Build 40+ features<br>
    4. Train RF / GB / XGB<br>
    5. Select best model<br>
    6. Run backtest<br>
    7. Compute metrics<br>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<div style='font-size:0.7rem;color:#334155'>Data: {config.START_DATE} → today<br>"
                f"Initial capital: ${config.INITIAL_CAPITAL:,}<br>"
                f"Transaction cost: {config.TRANSACTION_COST*100:.1f}%</div>",
                unsafe_allow_html=True)

# ─── Main Header ──────────────────────────────────────────────────────────────

st.markdown(f"""
<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:24px'>
  <div>
    <h1 style='margin:0;font-size:2rem;font-weight:700'>{ticker} Dashboard</h1>
    <p style='margin:4px 0 0 0;color:#64748b;font-size:0.9rem'>
      Machine learning-powered stock analysis and backtesting
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

has_results = False
pipeline_data = None

if run_btn:
    cached_pipeline.clear()
    progress_bar = st.progress(0)
    status = st.empty()
    steps = [
        (15, "Downloading OHLCV data from Yahoo Finance..."),
        (30, "Cleaning and validating dataset..."),
        (50, "Engineering 40+ technical features..."),
        (70, "Training RandomForest, GradientBoosting, XGBoost..."),
        (85, "Running trading backtest..."),
        (95, "Calculating performance metrics..."),
        (100, "Pipeline complete!"),
    ]
    try:
        for pct, msg in steps[:-1]:
            status.info(msg)
            progress_bar.progress(pct)
            time.sleep(0.2)

        pipeline_data = cached_pipeline(ticker)
        progress_bar.progress(100)
        status.success("Pipeline complete!")
        time.sleep(0.5)
        progress_bar.empty()
        status.empty()
        has_results = True
    except Exception as e:
        status.error(f"Pipeline failed: {e}")
        st.stop()
else:
    if os.path.exists(os.path.join(OUT_DIR, "final_metrics.json")):
        try:
            pipeline_data = cached_pipeline(ticker)
            has_results = True
        except Exception:
            pass

if not has_results or pipeline_data is None:
    st.info("Select a ticker and click Run Pipeline to start the analysis.")
    st.markdown(f"""
    <div style='margin-top:40px;text-align:center;color:#334155'>
      <div style='display:flex;justify-content:center;margin-bottom:12px;opacity:0.5'>
        {ICONS['chart'].replace('18px', '64px')}
      </div>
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
signal_vec   = ICONS['arrow_up'] if last_pred == 1 else ICONS['arrow_down']

col_sig, col_price, col_change = st.columns([2, 1, 1])
with col_sig:
    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:24px;padding:16px;
    background:#111827;border:1px solid #1e2d45;border-radius:12px;margin-bottom:20px'>
      <div>
        <div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:0.1em'>Latest Signal</div>
        <span class='signal-badge {signal_css}'>{signal_vec} {signal_label}</span>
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
st.markdown(f"<div class='section-header'>{ICONS['briefcase']} Backtest Performance</div>", unsafe_allow_html=True)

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
    "Price & Signals",
    "Portfolio Backtest",
    "Model Performance",
    "Feature Analysis",
    "Trade Log"
])

# ─── Tab 1: Price Chart & Signals ────────────────────────────────────────────
with tab1:
    days_options = {"3M": 90, "6M": 180, "1Y": 365, "2Y": 730, "All": 9999}
    sel_range = st.radio("Time Range", list(days_options.keys()), index=2, horizontal=True)
    n_days = days_options[sel_range]
    chart_df = df.tail(n_days).copy()

    show_sma = st.checkbox("SMA 20/50/200", value=True)
    show_bb  = st.checkbox("Bollinger Bands", value=True)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("", "RSI", "Volume")
    )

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

    # Markers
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
        fig.add_trace(go.Scatter(
            x=chart_df.index, y=chart_df['RSI'], name='RSI',
            line=dict(color='#60a5fa', width=1.5), showlegend=False
        ), row=2, col=1)
        fig.add_hline(y=70, line=dict(color='#ef4444', width=1, dash='dot'), row=2, col=1)
        fig.add_hline(y=30, line=dict(color='#10b981', width=1, dash='dot'), row=2, col=1)

    # Volume
    vol_colors = ['#10b981' if c >= o else '#ef4444' for c, o in zip(chart_df['Close'], chart_df['Open'])]
    fig.add_trace(go.Bar(
        x=chart_df.index, y=chart_df['Volume'], name='Volume',
        marker_color=vol_colors, opacity=0.7, showlegend=False
    ), row=3, col=1)

    fig.update_layout(**PLOTLY_LAYOUT, height=700, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

# ─── Tab 2: Portfolio Backtest ────────────────────────────────────────────────
with tab2:
    st.markdown(f"<div class='section-header'>{ICONS['layers']} Portfolio Value vs Buy & Hold</div>", unsafe_allow_html=True)
    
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
    fig_port.update_layout(**PLOTLY_LAYOUT, height=380)
    st.plotly_chart(fig_port, use_container_width=True)

    # Drawdown chart
    pv = portfolio_df['portfolio_value']
    drawdown = (pv - pv.cummax()) / pv.cummax() * 100
    fig_dd = go.Figure(go.Scatter(x=drawdown.index, y=drawdown.values, fill='tozeroy', 
                                fillcolor='rgba(239,68,68,0.15)', line=dict(color='#ef4444')))
    fig_dd.update_layout(**PLOTLY_LAYOUT, height=220, yaxis_title="Drawdown (%)")
    st.markdown(f"<div class='section-header'>{ICONS['arrow_down']} Drawdown</div>", unsafe_allow_html=True)
    st.plotly_chart(fig_dd, use_container_width=True)

# ─── Tab 3: Model Performance ─────────────────────────────────────────────────
with tab3:
    st.markdown(f"<div class='section-header'>{ICONS['cpu']} Model Comparison</div>", unsafe_allow_html=True)
    model_rows = []
    for name, res in results.items():
        row = {'Model': name, **res['metrics']}
        row['Best'] = 'BEST' if name == best_name else ''
        model_rows.append(row)
    st.dataframe(pd.DataFrame(model_rows), hide_index=True, use_container_width=True)

    cats = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    fig_radar = go.Figure()
    colors_radar = {'RandomForest': '#00d4ff', 'GradientBoosting': '#f59e0b', 'XGBoost': '#a78bfa'}
    for name, res in results.items():
        m = res['metrics']
        vals = [m['accuracy'], m['precision'], m['recall'], m['f1'], m['roc_auc']]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(r=vals, theta=cats+[cats[0]], fill='toself', name=name,
                                         line=dict(color=colors_radar.get(name, '#60a5fa'), width=2)))
    fig_radar.update_layout(**PLOTLY_LAYOUT, height=400, polar=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig_radar, use_container_width=True)

# ─── Tab 4: Feature Analysis ──────────────────────────────────────────────────
with tab4:
    st.markdown(f"<div class='section-header'>{ICONS['search']} Feature Importance</div>", unsafe_allow_html=True)
    fi_path = os.path.join(OUT_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        fi_df = pd.read_csv(fi_path).head(30)
        fig_fi = go.Figure(go.Bar(x=fi_df['importance'], y=fi_df['feature'], orientation='h',
                                 marker=dict(color=fi_df['importance'], colorscale='Viridis')))
        fig_fi.update_layout(**PLOTLY_LAYOUT, height=700, yaxis_autorange='reversed')
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Feature importance not available.")

# ─── Tab 5: Trade Log ─────────────────────────────────────────────────────────
with tab5:
    st.markdown(f"<div class='section-header'>{ICONS['list']} Trade Log</div>", unsafe_allow_html=True)
    if not trades_df.empty:
        display_trades = trades_df.copy()
        st.dataframe(display_trades, use_container_width=True, hide_index=True)
    else:
        st.info("No trades executed.")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='margin-top:60px;padding:20px 0;border-top:1px solid #1e2d45;
text-align:center;color:#334155;font-size:0.75rem'>
  ML Stock Predictor · Built with Streamlit, scikit-learn & Plotly · 
  <span style='color:#475569'>⚠️ For educational purposes only — not financial advice</span>
</div>
""", unsafe_allow_html=True)
