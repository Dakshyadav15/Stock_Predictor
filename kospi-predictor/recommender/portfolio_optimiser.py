"""
Portfolio Optimiser — Inverse-Variance Weighted Allocation
===========================================================
Uses prediction confidence and historical volatility to compute
portfolio weights via inverse-variance weighting.
"""
import numpy as np

class PortfolioOptimiser:
    def __init__(self):
        self.risk_profiles = {
            'conservative':  {'max_single': 0.15, 'vol_scale': 0.5},
            'balanced':      {'max_single': 0.25, 'vol_scale': 1.0},
            'aggressive':    {'max_single': 0.40, 'vol_scale': 1.5},
        }

    def optimise(self, stock_results: list, risk_profile: str = 'balanced') -> dict:
        """
        Computes portfolio weights from prediction results.

        Args:
            stock_results: list of dicts with keys: ticker, name, confidence, 
                           signal, volatility
            risk_profile: 'conservative', 'balanced', or 'aggressive'

        Returns:
            dict with portfolio weights, expected metrics
        """
        profile = self.risk_profiles.get(risk_profile, self.risk_profiles['balanced'])

        # Only invest in stocks predicted UP
        bullish = [r for r in stock_results if r['signal'] == 'UP']

        if not bullish:
            return {
                'allocation': {},
                'cash_pct': 100.0,
                'strategy': 'ALL CASH — no bullish signals detected',
            }

        # Inverse-variance weighting: higher confidence & lower vol → more weight
        scores = []
        for r in bullish:
            conf = r['confidence'] / 100.0
            vol  = r.get('volatility', 0.02) + 1e-8
            # Score = confidence / volatility, scaled by risk appetite
            score = (conf / vol) * profile['vol_scale']
            scores.append(score)

        scores = np.array(scores)
        raw_weights = scores / scores.sum()

        # Cap individual positions
        max_w = profile['max_single']
        capped = np.minimum(raw_weights, max_w)
        capped = capped / capped.sum()

        allocation = {}
        for i, r in enumerate(bullish):
            allocation[r['ticker']] = {
                'name':   r['name'],
                'weight': round(float(capped[i]) * 100, 1),
                'signal': r['signal'],
                'confidence': r['confidence'],
            }

        # If fewer bullish stocks, hold extra cash
        invested_pct = sum(a['weight'] for a in allocation.values())
        cash_pct = max(0, 100 - invested_pct)

        return {
            'allocation': allocation,
            'cash_pct':   round(cash_pct, 1),
            'risk_profile': risk_profile,
            'n_positions': len(allocation),
        }
