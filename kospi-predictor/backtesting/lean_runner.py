"""
Backtesting Engine — Walk-Forward Historical Signal Replay
===========================================================
Replays model predictions against actual historical price movements
to compute real Sharpe Ratio, Max Drawdown, Win Rate, and P&L.
"""
import numpy as np
import pandas as pd

class BacktestEngine:
    def __init__(self, initial_capital=100_000_000):  # 100M KRW
        self.initial_capital = initial_capital

    def run(self, predictions: np.ndarray, actual_returns: np.ndarray, ticker: str = '') -> dict:
        """
        Replay predictions against actual next-day returns.
        
        Args:
            predictions: array of 0 (UP/BUY) or 1 (DOWN/SELL) signals
            actual_returns: array of actual next-day percentage returns
            ticker: stock code for reporting
            
        Returns:
            Dictionary of backtest performance metrics
        """
        n = min(len(predictions), len(actual_returns))
        predictions = predictions[:n]
        actual_returns = actual_returns[:n]

        # Strategy: go long (+1) on UP signal, go short/flat (-1) on DOWN
        positions = np.where(predictions == 0, 1.0, -1.0)

        # Daily strategy returns = position * actual market return
        strategy_returns = positions * actual_returns

        # Cumulative equity curve
        equity = self.initial_capital * (1 + strategy_returns).cumprod()

        # ── Performance Metrics ───────────────────────────────────
        total_return = (equity[-1] / self.initial_capital - 1) * 100

        # Annualised return (252 trading days)
        n_years = n / 252
        cagr = ((equity[-1] / self.initial_capital) ** (1 / max(n_years, 0.01)) - 1) * 100

        # Sharpe Ratio (annualised, risk-free = 3.5% for Korean bonds)
        risk_free_daily = 0.035 / 252
        excess = strategy_returns - risk_free_daily
        sharpe = (excess.mean() / (excess.std() + 1e-10)) * np.sqrt(252)

        # Maximum Drawdown
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        max_drawdown = drawdown.min() * 100

        # Win Rate
        wins = (strategy_returns > 0).sum()
        total_trades = (strategy_returns != 0).sum()
        win_rate = (wins / max(total_trades, 1)) * 100

        # Profit Factor
        gross_profit = strategy_returns[strategy_returns > 0].sum()
        gross_loss   = abs(strategy_returns[strategy_returns < 0].sum())
        profit_factor = gross_profit / max(gross_loss, 1e-10)

        return {
            'ticker':        ticker,
            'total_return':  round(total_return, 2),
            'cagr':          round(cagr, 2),
            'sharpe':        round(sharpe, 2),
            'max_drawdown':  round(max_drawdown, 2),
            'win_rate':      round(win_rate, 2),
            'profit_factor': round(profit_factor, 2),
            'n_trades':      int(total_trades),
            'final_equity':  round(float(equity[-1]), 0),
        }
