"""
KOSPI TOP-5 — FULLY INTEGRATED PREDICTION SYSTEM v3
=====================================================
End-to-end pipeline that connects ALL modules:
  1. Data Download       (data/download_fdr.py)
  2. Feature Engineering (aggregated statistics, not flattened)
  3. ML Prediction       (ml/models/xgboost_model.py) — Binary UP/DOWN
  4. Backtesting         (backtesting/lean_runner.py) — Real Sharpe/DD/WinRate
  5. Stock Ranking       (recommender/collaborative_filter.py)
  6. Portfolio Allocation(recommender/portfolio_optimiser.py)
"""
import os, sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ml.models.xgboost_model import XGBoostPredictor
from backtesting.lean_runner import BacktestEngine
from recommender.collaborative_filter import CollaborativeFilter
from recommender.portfolio_optimiser import PortfolioOptimiser

# ── Top 5 KOSPI Blue-Chips ────────────────────────────────────────
TOP5 = {
    '005930': 'Samsung Electronics',
    '000660': 'SK Hynix',
    '373220': 'LG Energy Solution',
    '207940': 'Samsung Biologics',
    '005380': 'Hyundai Motor',
}

# ── Feature Engineering (Aggregated Statistics) ───────────────────
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and return enriched DataFrame."""
    df = df.copy()
    c = df['Close'].astype(float)
    h = df['High'].astype(float)
    l = df['Low'].astype(float)
    v = df['Volume'].astype(float)

    # Moving Averages
    df['SMA5']  = c.rolling(5).mean()
    df['SMA20'] = c.rolling(20).mean()
    df['EMA12'] = c.ewm(span=12, adjust=False).mean()
    df['EMA26'] = c.ewm(span=26, adjust=False).mean()

    # MACD
    df['MACD']      = df['EMA12'] - df['EMA26']
    df['MACD_Sig']  = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Sig']

    # Bollinger Bands
    bb_m = c.rolling(20).mean()
    bb_s = c.rolling(20).std()
    df['BB_Pct'] = (c - (bb_m - 2*bb_s)) / (4*bb_s + 1e-10)

    # RSI
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta).clip(lower=0).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-10)))

    # ATR
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()

    # OBV
    df['OBV'] = (np.sign(c.diff()) * v).fillna(0).cumsum()

    # Volume Ratio
    df['VolRatio'] = v / (v.rolling(20).mean() + 1e-10)

    # Returns & Volatility
    df['Return']  = c.pct_change()
    df['Vol10']   = df['Return'].rolling(10).std()
    df['Vol30']   = df['Return'].rolling(30).std()
    df['ROC5']    = c.pct_change(5)
    df['ROC20']   = c.pct_change(20)

    return df


def build_aggregated_features(df: pd.DataFrame, window: int = 20):
    """
    Instead of flattening raw windows, compute AGGREGATED STATISTICS
    per window: mean, std, slope, last_value for each indicator.
    This keeps feature count compact (~60) regardless of window size.
    """
    indicator_cols = [
        'Close', 'Volume', 'SMA5', 'SMA20',
        'MACD', 'MACD_Hist', 'BB_Pct', 'RSI', 'ATR',
        'OBV', 'VolRatio', 'Return', 'Vol10', 'ROC5', 'ROC20',
    ]

    df = compute_indicators(df)
    df = df.dropna().reset_index(drop=True)

    raw = df[indicator_cols].values.astype(np.float64)

    # Z-score normalise entire matrix
    means = raw.mean(axis=0)
    stds  = raw.std(axis=0) + 1e-8
    raw   = (raw - means) / stds

    # Binary labels: UP (0) if next-day return > 0, else DOWN (1)
    fwd_ret = df['Close'].pct_change().shift(-1).values
    labels  = (fwd_ret <= 0).astype(np.int32)  # 0=UP, 1=DOWN

    # Build aggregated feature vectors
    n_samples = len(raw) - window
    n_indicators = len(indicator_cols)
    # 4 stats per indicator: mean, std, slope, last
    feat_dim = n_indicators * 4
    X = np.zeros((n_samples, feat_dim), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int32)

    for i in range(n_samples):
        chunk = raw[i : i + window]
        agg = []
        for col in range(n_indicators):
            series = chunk[:, col]
            agg.append(series.mean())
            agg.append(series.std())
            # Linear slope via simple regression
            x_axis = np.arange(window, dtype=np.float64)
            slope = np.polyfit(x_axis, series, 1)[0] if series.std() > 1e-10 else 0.0
            agg.append(slope)
            agg.append(series[-1])  # last value
        X[i] = np.array(agg, dtype=np.float32)
        y[i] = labels[i + window - 1]

    # Drop last sample (no valid forward label)
    X, y = X[:-1], y[:-1]

    # Actual returns for backtesting (aligned with predictions)
    actual_returns = df['Return'].values[window : window + len(y)]

    # Latest window for live inference
    last_chunk = raw[-window:]
    last_agg = []
    for col in range(n_indicators):
        series = last_chunk[:, col]
        last_agg.append(series.mean())
        last_agg.append(series.std())
        x_axis = np.arange(window, dtype=np.float64)
        slope = np.polyfit(x_axis, series, 1)[0] if series.std() > 1e-10 else 0.0
        last_agg.append(slope)
        last_agg.append(series[-1])
    last_window = np.array(last_agg, dtype=np.float32).reshape(1, -1)

    # Latest volatility for portfolio optimiser
    last_vol = df['Vol30'].iloc[-1] if not np.isnan(df['Vol30'].iloc[-1]) else 0.02

    return X, y, actual_returns, last_window, last_vol, feat_dim


# ── Per-Ticker: Train → Predict → Backtest ───────────────────────
def process_ticker(ticker: str, name: str, df: pd.DataFrame, backtester: BacktestEngine):
    if len(df) < 150:
        print(f"  ⚠  {name}: insufficient data ({len(df)} rows), skipping.")
        return None

    X, y, actual_returns, last_window, volatility, feat_dim = build_aggregated_features(df, window=20)
    print(f"     Features: {feat_dim} aggregated stats | {len(X)} samples | Binary UP/DOWN")

    # Walk-forward split
    split = int(len(X) * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    # Train XGBoost
    model = XGBoostPredictor(n_estimators=500, max_depth=4, eta=0.02, subsample=0.8, colsample_bytree=0.7)
    model.train(X_tr, y_tr, X_va, y_va)

    # Validation accuracy
    val_preds = model.model.predict(X_va)
    val_acc = (val_preds == y_va).mean() * 100

    # ── BACKTEST on validation period ─────────────────────────────
    val_returns = actual_returns[split : split + len(val_preds)]
    bt = backtester.run(val_preds, val_returns, ticker=ticker)

    # ── LIVE INFERENCE ────────────────────────────────────────────
    signal = model.predict(last_window)

    return {
        'ticker':     ticker,
        'name':       name,
        'val_acc':    round(val_acc, 2),
        'signal':     signal['signal'],
        'confidence': round(signal['confidence'] * 100, 2),
        'volatility': volatility,
        'backtest':   bt,
    }


# ── Main Pipeline ─────────────────────────────────────────────────
def main():
    print()
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║    KOSPI TOP-5 — FULLY INTEGRATED PREDICTION SYSTEM v3      ║")
    print("║    ML Predict → Backtest → Rank → Portfolio Allocate        ║")
    print("╠════════════════════════════════════════════════════════════════╣")
    print("║  Aggregated Features · Binary UP/DOWN · Real Backtesting    ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    print()

    # ─── STAGE 1: DATA DOWNLOAD ───────────────────────────────────
    print("[STAGE 1] 📡 Downloading Historical Data")
    print("─" * 50)
    import FinanceDataReader as fdr
    frames = {}
    for code, name in TOP5.items():
        print(f"  Fetching {name} ({code})…", end=" ")
        try:
            df = fdr.DataReader(code, '2020-01-01')
            frames[code] = df
            print(f"✅ {len(df)} days")
        except Exception as e:
            print(f"❌ {e}")

    # ─── STAGE 2: TRAIN + PREDICT + BACKTEST ─────────────────────
    print(f"\n[STAGE 2] 🧠 Train → Predict → Backtest")
    print("─" * 50)
    backtester = BacktestEngine(initial_capital=100_000_000)
    results = []

    for code, name in TOP5.items():
        if code not in frames:
            continue
        print(f"\n  📈 {name} ({code})")
        res = process_ticker(code, name, frames[code], backtester)
        if res:
            results.append(res)
            bt = res['backtest']
            print(f"     → Signal: {res['signal']}  |  Conf: {res['confidence']:.1f}%  |  Val Acc: {res['val_acc']:.1f}%")
            print(f"     → Backtest: Sharpe {bt['sharpe']:.2f}  |  CAGR {bt['cagr']:.1f}%  |  MaxDD {bt['max_drawdown']:.1f}%  |  WinRate {bt['win_rate']:.1f}%")

    if not results:
        print("\n  No results.")
        return

    # ─── STAGE 3: STOCK RANKING ──────────────────────────────────
    print(f"\n[STAGE 3] 🏆 Collaborative Scoring & Ranking")
    print("─" * 50)
    cf = CollaborativeFilter()
    scores = cf.score_candidates(results)
    for ticker, score in scores.items():
        name = TOP5[ticker]
        print(f"  {name:.<30s} Composite Score: {score:.4f}")

    # ─── STAGE 4: PORTFOLIO ALLOCATION ───────────────────────────
    print(f"\n[STAGE 4] 💼 Portfolio Optimisation")
    print("─" * 50)
    optimiser = PortfolioOptimiser()
    portfolio = optimiser.optimise(results, risk_profile='balanced')

    if portfolio['allocation']:
        for ticker, info in portfolio['allocation'].items():
            print(f"  {info['name']:.<30s} {info['weight']:>5.1f}%  (Conf: {info['confidence']:.1f}%)")
        print(f"  {'Cash Reserve':.<30s} {portfolio['cash_pct']:>5.1f}%")
    else:
        print(f"  {portfolio['strategy']}")

    # ─── CONSOLIDATED DASHBOARD ──────────────────────────────────
    print()
    print("┌──────────┬────────────────────────────┬────────┬───────┬─────────┬────────┬─────────┬──────────┐")
    print("│  Ticker  │  Company                   │ Signal │ Conf  │ Val Acc │ Sharpe │  CAGR   │ Win Rate │")
    print("├──────────┼────────────────────────────┼────────┼───────┼─────────┼────────┼─────────┼──────────┤")
    for r in results:
        bt = r['backtest']
        sig_icon = '🟢' if r['signal'] == 'UP' else '🔴'
        print(f"│  {r['ticker']}  │  {r['name']:<26s}│ {sig_icon}{r['signal']:<4s} │{r['confidence']:>5.1f}% │ {r['val_acc']:>5.1f}%  │ {bt['sharpe']:>+5.2f} │ {bt['cagr']:>+6.1f}% │  {bt['win_rate']:>5.1f}%  │")
    print("└──────────┴────────────────────────────┴────────┴───────┴─────────┴────────┴─────────┴──────────┘")

    # ── Aggregate
    ups   = sum(1 for r in results if r['signal'] == 'UP')
    downs = sum(1 for r in results if r['signal'] == 'DOWN')
    avg_conf = np.mean([r['confidence'] for r in results])
    avg_acc  = np.mean([r['val_acc'] for r in results])
    avg_sharpe = np.mean([r['backtest']['sharpe'] for r in results])

    outlook = '🟢 BULLISH' if ups > downs else ('🔴 BEARISH' if downs > ups else '🟡 MIXED')

    print(f"\n  📊 Market Outlook:    {outlook}")
    print(f"  📈 Avg Confidence:   {avg_conf:.1f}%")
    print(f"  🎯 Avg Val Accuracy: {avg_acc:.1f}%")
    print(f"  📐 Avg Sharpe Ratio: {avg_sharpe:+.2f}")
    print()

if __name__ == '__main__':
    main()
