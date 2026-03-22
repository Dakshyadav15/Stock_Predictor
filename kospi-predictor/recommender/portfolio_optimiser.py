import numpy as np

class PortfolioOptimiser:
    def __init__(self):
        self.risk_profiles = {
            'conservative': {'volatility_target': 0.10},
            'balanced': {'volatility_target': 0.15},
            'aggressive': {'volatility_target': 0.25}
        }

    def optimise(self, scored_candidates: dict, risk_profile: str = 'balanced', top_n: int = 10) -> dict:
        """
        Applies mean-variance optimisation to generate portfolio weights.
        Returns dictionary of {ticker: weight}.
        """
        target = self.risk_profiles.get(risk_profile, self.risk_profiles['balanced'])
        
        # Sort candidates by CF score
        sorted_tickers = sorted(scored_candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        # Mocking PyPortfolioOpt mean-variance optimisation weights
        # Generating random weights that sum to 1 for the simulation
        weights = np.random.dirichlet(np.ones(len(sorted_tickers)), size=1)[0]
        
        portfolio = {ticker: round(weight, 4) for (ticker, _), weight in zip(sorted_tickers, weights)}
        return portfolio
