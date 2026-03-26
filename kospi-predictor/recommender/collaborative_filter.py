"""
Collaborative Filter — Prediction-Quality Stock Ranker
=======================================================
Ranks stocks by combining prediction confidence with
historical risk-adjusted return metrics.
"""
import numpy as np

class CollaborativeFilter:
    def __init__(self):
        pass

    def score_candidates(self, stock_results: list) -> dict:
        """
        Scores and ranks candidate stocks using a composite metric:
          score = (confidence * 0.4) + (val_accuracy * 0.3) + (sharpe_norm * 0.3)

        Args:
            stock_results: list of dicts with keys: ticker, name, confidence,
                           val_acc, backtest (dict with sharpe)

        Returns:
            dict of {ticker: composite_score}  sorted descending
        """
        scores = {}

        # Normalise Sharpe ratios across all candidates
        sharpes = [r.get('backtest', {}).get('sharpe', 0) for r in stock_results]
        max_sharpe = max(abs(s) for s in sharpes) if sharpes else 1.0

        for r in stock_results:
            conf     = r['confidence'] / 100.0
            val_acc  = r['val_acc'] / 100.0
            sharpe   = r.get('backtest', {}).get('sharpe', 0)
            sharpe_n = (sharpe / max_sharpe) if max_sharpe > 0 else 0

            # Composite weighted score
            composite = (conf * 0.4) + (val_acc * 0.3) + (max(sharpe_n, 0) * 0.3)
            scores[r['ticker']] = round(composite, 4)

        # Sort descending
        scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        return scores
