"""
KOSPI Predictor — Streamlit Dashboard
Deployable to Streamlit Community Cloud (no Docker needed).
Run locally: streamlit run streamlit_app.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="KOSPI Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp { background-color: #0e1117; }
    
    /* Card style */
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 6px 0;
    }
    .signal-up   { color: #48bb78; font-size: 1.4rem; font-weight: 700; }
    .signal-down { color: #fc8181; font-size: 1.4rem; font-weight: 700; }
    .signal-neut { color: #f6c90e; font-size: 1.4rem; font-weight: 700; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] { background: #151b25; }
    
    /* Header gradient */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    risk_profile = st.selectbox(
        "Risk Profile",
        ["conservative", "balanced", "aggressive"],
        index=1,
    )
    start_year = st.selectbox("Training History", ["2019", "2020", "2021"], index=0)
    run_btn = st.button("🚀 Run Prediction Pipeline", use_container_width=True, type="primary")
    
    st.markdown("---")
    st.markdown("### 📌 Top 5 KOSPI Tickers")
    tickers_info = {
        '005930': 'Samsung Electronics',
        '000660': 'SK Hynix',
        '373220': 'LG Energy Solution',
        '207940': 'Samsung Biologics',
        '005380': 'Hyundai Motor',
    }
    for code, name in tickers_info.items():
        st.markdown(f"`{code}` — {name}")

    st.markdown("---")
    st.markdown("**Prediction Frequency:** Weekly")
    st.markdown("**Model:** XGBoost (Binary)")
    st.markdown("**Features:** 80 technical indicators")
    st.markdown("**Validation:** Walk-Forward 80/20")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# ── Header ────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📈 KOSPI Prediction Dashboard</p>', unsafe_allow_html=True)
st.markdown("**Real-time Korean Stock Market Signal Intelligence** · Top 5 Blue-Chip Stocks")
st.divider()

# ── Cached Pipeline Run ───────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_pipeline(start_year: str, risk_profile: str):
    from infer_top5 import run_pipeline, TOP5
    results, scores, portfolio = run_pipeline(tickers=TOP5)
    return results, scores, portfolio

# ── Initialise / Run ──────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

if run_btn:
    with st.spinner("🔄 Downloading data & training weekly models... (takes ~60s)"):
        try:
            results, scores, portfolio = load_pipeline.clear() or load_pipeline(start_year, risk_profile)
            st.session_state.results  = results
            st.session_state.scores   = scores
            st.session_state.portfolio = portfolio
            st.success("✅ Pipeline complete!")
        except Exception as e:
            st.error(f"❌ Pipeline error: {e}")
            st.stop()

results  = st.session_state.get("results")
scores   = st.session_state.get("scores", {})
portfolio = st.session_state.get("portfolio", {})

# ── Placeholder when not yet run ──────────────────────────────────
if not results:
    st.info("👈 Configure settings in the sidebar and click **Run Prediction Pipeline** to begin.")
    
    # Show sample UI preview
    cols = st.columns(5)
    sample = [
        ("005930", "Samsung", "–", "–", "–"),
        ("000660", "SK Hynix", "–", "–", "–"),
        ("373220", "LG Energy", "–", "–", "–"),
        ("207940", "Samsung Bio", "–", "–", "–"),
        ("005380", "Hyundai", "–", "–", "–"),
    ]
    for col, (code, name, sig, conf, acc) in zip(cols, sample):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <small style='color:#718096'>{code}</small><br>
                <b style='color:#e2e8f0'>{name}</b><br>
                <span style='color:#718096'>Signal: {sig}</span><br>
                <span style='color:#718096'>Confidence: {conf}</span>
            </div>""", unsafe_allow_html=True)
    st.stop()

# ── SIGNAL CARDS ─────────────────────────────────────────────────
st.subheader("📊 Live Directional Signals")
cols = st.columns(len(results))
for col, r in zip(cols, results):
    bt = r['backtest']
    signal_class = "signal-up" if r['signal'] == 'UP' else ("signal-down" if r['signal'] == 'DOWN' else "signal-neut")
    icon = "🟢" if r['signal'] == 'UP' else ("🔴" if r['signal'] == 'DOWN' else "🟡")
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <small style='color:#718096'>{r['ticker']}</small><br>
            <b style='color:#e2e8f0'>{r['name']}</b><br>
            <span class='{signal_class}'>{icon} {r['signal']}</span><br>
            <small style='color:#a0aec0'>Confidence: <b>{r['confidence']:.1f}%</b></small><br>
            <small style='color:#a0aec0'>Val Accuracy: <b>{r['val_acc']:.1f}%</b></small>
        </div>""", unsafe_allow_html=True)

st.divider()

# ── TWO-COLUMN LAYOUT ─────────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    # ── Price Chart ───────────────────────────────────────────────
    st.subheader("📉 Weekly Price History")
    selected_ticker = st.selectbox(
        "Select stock",
        options=[r['ticker'] for r in results],
        format_func=lambda x: next(r['name'] for r in results if r['ticker'] == x),
    )
    sel_res = next(r for r in results if r['ticker'] == selected_ticker)
    weekly = sel_res.get('weekly_data')

    if weekly is not None and not weekly.empty:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=weekly.index,
            open=weekly['Open'],
            high=weekly['High'],
            low=weekly['Low'],
            close=weekly['Close'],
            name='Price',
            increasing_line_color='#48bb78',
            decreasing_line_color='#fc8181',
        ))
        fig.update_layout(
            height=380,
            paper_bgcolor='#0e1117',
            plot_bgcolor='#0e1117',
            font=dict(color='#a0aec0'),
            xaxis=dict(showgrid=False, color='#4a5568'),
            yaxis=dict(showgrid=True, gridcolor='#1a202c', color='#4a5568'),
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False,
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Backtest Metrics ──────────────────────────────────────────
    st.subheader("🧪 Backtest Metrics")
    bt_cols = st.columns(4)
    bt = sel_res['backtest']
    metrics = [
        ("Sharpe Ratio", f"{bt['sharpe']:+.2f}", bt['sharpe'] > 0),
        ("CAGR",         f"{bt['cagr']:+.1f}%", bt['cagr'] > 0),
        ("Max Drawdown", f"{bt['max_drawdown']:.1f}%", bt['max_drawdown'] > -20),
        ("Win Rate",     f"{bt['win_rate']:.1f}%",  bt['win_rate'] > 50),
    ]
    for c, (label, val, positive) in zip(bt_cols, metrics):
        color = "#48bb78" if positive else "#fc8181"
        c.markdown(f"""<div class='metric-card' style='text-align:center'>
            <small style='color:#718096'>{label}</small><br>
            <b style='color:{color};font-size:1.3rem'>{val}</b>
        </div>""", unsafe_allow_html=True)

with right:
    # ── Portfolio Allocation ──────────────────────────────────────
    st.subheader("💼 Portfolio Allocation")
    alloc = portfolio.get('allocation', {})
    cash  = portfolio.get('cash_pct', 100)

    if alloc:
        pie_labels = [info['name'] for info in alloc.values()] + ['Cash']
        pie_values = [info['weight'] for info in alloc.values()] + [cash]
        colors = ['#667eea', '#764ba2', '#48bb78', '#f6c90e', '#fc8181', '#a0aec0']

        fig_pie = go.Figure(go.Pie(
            labels=pie_labels,
            values=pie_values,
            hole=0.55,
            marker_colors=colors[:len(pie_labels)],
            textfont=dict(color='#e2e8f0'),
        ))
        fig_pie.update_layout(
            height=280,
            paper_bgcolor='#0e1117',
            font=dict(color='#a0aec0'),
            showlegend=True,
            legend=dict(font=dict(color='#a0aec0')),
            margin=dict(l=0, r=0, t=10, b=10),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        for ticker, info in alloc.items():
            st.markdown(f"""
            <div class='metric-card' style='display:flex;justify-content:space-between'>
                <span style='color:#e2e8f0'>{info['name']}</span>
                <b style='color:#667eea'>{info['weight']:.1f}%</b>
            </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='metric-card' style='display:flex;justify-content:space-between'>
            <span style='color:#718096'>💵 Cash Reserve</span>
            <b style='color:#a0aec0'>{cash:.1f}%</b>
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("No bullish signals detected — holding 100% cash.")

    st.markdown("---")
    # ── Composite Scores ──────────────────────────────────────────
    st.subheader("🏆 Stock Ranking")
    if scores:
        score_df = pd.DataFrame([
            {'Ticker': t, 'Company': next(r['name'] for r in results if r['ticker'] == t), 'Score': s}
            for t, s in scores.items()
        ])
        fig_bar = px.bar(
            score_df.sort_values('Score', ascending=True),
            x='Score', y='Company', orientation='h',
            color='Score', color_continuous_scale='Viridis',
        )
        fig_bar.update_layout(
            height=240,
            paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
            font=dict(color='#a0aec0'),
            margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False, showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ── Full Results Table ────────────────────────────────────────────
st.subheader("📋 Full Prediction Summary")
table_data = []
for r in results:
    bt = r['backtest']
    table_data.append({
        'Ticker':       r['ticker'],
        'Company':      r['name'],
        'Signal':       r['signal'],
        'Confidence':   f"{r['confidence']:.1f}%",
        'Val Accuracy': f"{r['val_acc']:.1f}%",
        'Sharpe':       f"{bt['sharpe']:+.2f}",
        'CAGR':         f"{bt['cagr']:+.1f}%",
        'Win Rate':     f"{bt['win_rate']:.1f}%",
        'Composite Score': f"{scores.get(r['ticker'], 0):.4f}",
    })

st.dataframe(
    pd.DataFrame(table_data),
    use_container_width=True,
    hide_index=True,
)

st.caption("⚠️ This is a research tool only. Not financial advice. KOSPI predictions based on historical patterns only.")
