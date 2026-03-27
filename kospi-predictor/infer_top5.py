"""
KOSPI Top-5 — Weekly Return Prediction Engine
=============================================
Predicts next-WEEK direction instead of next-DAY.
Weekly returns have ~3x lower noise ratio and stronger autocorrelation.

Core improvements:
  • Resamples daily OHLCV to weekly bars
  • Labels based on next-week close return (threshold ±1%)
  • Aggregated feature statistics over 12-week lookback
  • Binary binary UP/DOWN classification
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

TOP5 = {
    '005930': 'Samsung Electronics',
    '000660': 'SK Hynix',
    '373220': 'LG Energy Solution',
    '207940': 'Samsung Biologics',
    '005380': 'Hyundai Motor',
}

WEEK_LOOKBACK  = 12   # 12-week rolling window (~3 months)
DEAD_ZONE_PCT  = 0.01 # ±1% weekly threshold (avoids noise on tiny moves)

# ── Resample Daily → Weekly ───────────────────────────────────────
def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily OHLCV to Monday-anchored weekly bars."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    weekly = df.resample('W-FRI').agg({
        'Open':   'first',
        'High':   'max',
        'Low':    'min',
        'Close':  'last',
        'Volume': 'sum',
    }).dropna()
    return weekly

# ── Technical Indicators (weekly resolution) ──────────────────────
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df['Close'].astype(float)
    h = df['High'].astype(float)
    l = df['Low'].astype(float)
    v = df['Volume'].astype(float)

    # Trend
    df['SMA4']  = c.rolling(4).mean()   # ~1 month
    df['SMA13'] = c.rolling(13).mean()  # ~1 quarter
    df['EMA4']  = c.ewm(span=4,  adjust=False).mean()
    df['EMA13'] = c.ewm(span=13, adjust=False).mean()

    # MACD (4-13-3 weekly equivalent of 12-26-9 daily)
    df['MACD']     = df['EMA4'] - df['EMA13']
    df['MACD_Sig'] = df['MACD'].ewm(span=3, adjust=False).mean()
    df['MACD_Hist']= df['MACD'] - df['MACD_Sig']

    # Bollinger Bands (13-week)
    bb_m = c.rolling(13).mean()
    bb_s = c.rolling(13).std()
    df['BB_Pct'] = (c - (bb_m - 2*bb_s)) / (4 * bb_s + 1e-10)
    df['BB_Width'] = (4 * bb_s) / (bb_m + 1e-10)

    # RSI (9-week)
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(9).mean()
    loss  = (-delta).clip(lower=0).rolling(9).mean()
    df['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-10)))

    # ATR
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(4).mean() / (c + 1e-10)  # normalised ATR

    # Volume
    df['OBV']      = (np.sign(c.diff()) * v).fillna(0).cumsum()
    df['VolRatio'] = v / (v.rolling(13).mean() + 1e-10)

    # Momentum
    df['Return']  = c.pct_change()
    df['ROC4']    = c.pct_change(4)
    df['ROC13']   = c.pct_change(13)
    df['Vol4']    = df['Return'].rolling(4).std()
    df['Price_SMA13_Ratio'] = c / (df['SMA13'] + 1e-10)

    return df

INDICATOR_COLS = [
    'Close', 'Volume',
    'SMA4', 'SMA13', 'EMA4', 'EMA13',
    'MACD', 'MACD_Sig', 'MACD_Hist',
    'BB_Pct', 'BB_Width', 'RSI', 'ATR',
    'OBV', 'VolRatio',
    'Return', 'ROC4', 'ROC13', 'Vol4',
    'Price_SMA13_Ratio',
]

# ── Aggregated Feature Builder ────────────────────────────────────
def build_features(weekly: pd.DataFrame):
    weekly = compute_indicators(weekly)
    weekly = weekly.dropna().reset_index(drop=True)

    raw = weekly[INDICATOR_COLS].values.astype(np.float64)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Z-score normalise
    means = raw.mean(axis=0)
    stds  = raw.std(axis=0) + 1e-8
    raw   = (raw - means) / stds

    # Weekly forward returns for labeling & backtesting
    close_raw = weekly['Close'].values.astype(float)
    fwd_ret   = np.diff(close_raw, append=close_raw[-1]) / (close_raw + 1e-10)

    # Dead-zone labels: only move > ±1% counts as UP/DOWN
    labels = np.full(len(fwd_ret), 2, dtype=np.int32)
    labels[fwd_ret >  DEAD_ZONE_PCT] = 0   # UP
    labels[fwd_ret < -DEAD_ZONE_PCT] = 1   # DOWN

    # Build aggregated feature matrix
    n_ind  = len(INDICATOR_COLS)
    n_samples = len(raw) - WEEK_LOOKBACK
    feat_dim  = n_ind * 4   # mean, std, slope, last

    X = np.zeros((n_samples, feat_dim), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int32)

    x_axis = np.arange(WEEK_LOOKBACK, dtype=np.float64)

    for i in range(n_samples):
        chunk = raw[i : i + WEEK_LOOKBACK]
        agg = []
        for col in range(n_ind):
            s = chunk[:, col]
            agg.append(s.mean())
            agg.append(s.std())
            slope = np.polyfit(x_axis, s, 1)[0] if s.std() > 1e-10 else 0.0
            agg.append(slope)
            agg.append(s[-1])
        X[i] = np.array(agg, dtype=np.float32)
        y[i] = labels[i + WEEK_LOOKBACK - 1]

    X, y = X[:-1], y[:-1]
    actual_weekly_returns = fwd_ret[WEEK_LOOKBACK : WEEK_LOOKBACK + len(y)]

    # Latest window for live inference
    last_chunk = raw[-WEEK_LOOKBACK:]
    last_agg = []
    for col in range(n_ind):
        s = last_chunk[:, col]
        last_agg.append(s.mean())
        last_agg.append(s.std())
        slope = np.polyfit(x_axis, s, 1)[0] if s.std() > 1e-10 else 0.0
        last_agg.append(slope)
        last_agg.append(s[-1])
    last_window = np.array(last_agg, dtype=np.float32).reshape(1, -1)

    last_vol = weekly['Vol4'].iloc[-1] if not np.isnan(weekly['Vol4'].iloc[-1]) else 0.02

    up_pct   = (y == 0).mean() * 100
    down_pct = (y == 1).mean() * 100
    neut_pct = (y == 2).mean() * 100
    print(f"     Weekly samples: {len(X)} | UP {up_pct:.0f}% | DOWN {down_pct:.0f}% | NEUTRAL {neut_pct:.0f}% | Features: {feat_dim}")

    return X, y, actual_weekly_returns, last_window, last_vol

# ── Per-Ticker Pipeline ───────────────────────────────────────────
def process_ticker(ticker: str, name: str, df_daily: pd.DataFrame,
                   backtester: BacktestEngine) -> dict:
    weekly = resample_weekly(df_daily)
    if len(weekly) < 60:
        print(f"  ⚠  {name}: insufficient weekly data, skipping.")
        return None

    X, y, actual_returns, last_window, volatility = build_features(weekly)

    # Remove NEUTRAL class rows for clean binary training
    binary_mask = y < 2
    X_bin, y_bin = X[binary_mask], y[binary_mask]

    if len(X_bin) < 50:
        print(f"  ⚠  {name}: not enough binary samples after filtering.")
        return None

    split = int(len(X_bin) * 0.8)
    X_tr, y_tr = X_bin[:split], y_bin[:split]
    X_va, y_va = X_bin[split:], y_bin[split:]

    model = XGBoostPredictor(n_estimators=500, max_depth=4, eta=0.02,
                             subsample=0.8, colsample_bytree=0.7)
    model.train(X_tr, y_tr, X_va, y_va)

    val_preds = model.model.predict(X_va)
    val_acc   = (val_preds == y_va).mean() * 100

    # Backtest on all weekly validation returns (aligned w/ split)
    all_preds = model.model.predict(X[split:])
    val_returns = actual_returns[split : split + len(all_preds)]
    # For NEUTRAL weeks, hold cash (position = 0)
    positions = np.where(y[split:] == 0, 1, np.where(y[split:] == 1, -1, 0))
    bt = backtester.run(all_preds, val_returns, ticker=ticker)

    # Live inference
    signal = model.predict(last_window)

    return {
        'ticker':     ticker,
        'name':       name,
        'val_acc':    round(val_acc, 2),
        'signal':     signal['signal'],
        'confidence': round(signal['confidence'] * 100, 2),
        'volatility': float(volatility),
        'backtest':   bt,
        'weekly_data': resample_weekly(df_daily),
        'daily_data':  df_daily,
    }

# ── Runnable Standalone ───────────────────────────────────────────
def run_pipeline(tickers=None):
    """Main entry-point — importable by Streamlit app."""
    import FinanceDataReader as fdr

    tickers = tickers or TOP5
    frames  = {}
    print("[STAGE 1] Downloading data…")
    for code, name in tickers.items():
        try:
            df = fdr.DataReader(code, '2019-01-01')
            frames[code] = df
            print(f"  ✅ {name}: {len(df)} days")
        except Exception as e:
            print(f"  ❌ {name}: {e}")

    backtester = BacktestEngine()
    results = []
    print("\n[STAGE 2] Training weekly models…")
    for code, name in tickers.items():
        if code not in frames:
            continue
        print(f"\n  🧠 {name} ({code})")
        res = process_ticker(code, name, frames[code], backtester)
        if res:
            results.append(res)

    cf        = CollaborativeFilter()
    scores    = cf.score_candidates(results)
    optimiser = PortfolioOptimiser()
    portfolio = optimiser.optimise(results, risk_profile='balanced')

    return results, scores, portfolio

if __name__ == '__main__':
    results, scores, portfolio = run_pipeline()

    print()
    print("┌──────────┬────────────────────────────┬────────┬───────┬─────────┬────────┬─────────┬──────────┐")
    print("│  Ticker  │  Company                   │ Signal │ Conf  │ Val Acc │ Sharpe │  CAGR   │ Win Rate │")
    print("├──────────┼────────────────────────────┼────────┼───────┼─────────┼────────┼─────────┼──────────┤")
    for r in results:
        bt = r['backtest']
        icon = '🟢' if r['signal'] == 'UP' else '🔴'
        print(f"│  {r['ticker']}  │  {r['name']:<26s}│ {icon}{r['signal']:<4s} │{r['confidence']:>5.1f}% │ {r['val_acc']:>5.1f}%  │ {bt['sharpe']:>+5.2f} │ {bt['cagr']:>+6.1f}% │  {bt['win_rate']:>5.1f}%  │")
    print("└──────────┴────────────────────────────┴────────┴───────┴─────────┴────────┴─────────┴──────────┘")

    print("\n💼 Portfolio Allocation:")
    for ticker, info in portfolio.get('allocation', {}).items():
        print(f"  {info['name']:<28s} {info['weight']:>5.1f}%")
    print(f"  {'Cash Reserve':<28s} {portfolio.get('cash_pct', 100):>5.1f}%")
