import time
import json

class LeanRunner:
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir

    def load_strategy(self, strategy_name: str):
        # Mocking the load process of a Lean AlgorithmBase subclass
        print(f"Loading strategy: {strategy_name}")
        return True

    def run(self, job_id: str, config: dict):
        """
        Executes the Lean Engine backtest iteratively.
        """
        print(f"[{job_id}] Initialising Lean engine for strategy: {config.get('strategy')}")
        self.load_strategy(config.get('strategy'))
        
        print(f"[{job_id}] Replaying historical KOSPI/KOSDAQ data from {config.get('start_date')} to {config.get('end_date')}...")
        
        # Mocking processing time for backtest replay over CSV
        time.sleep(3)
        
        # Mocking performance report returned by Lean Engine
        result = {
            "job_id": job_id,
            "status": "COMPLETED",
            "metrics": {
                "Sharpe Ratio": 1.85,
                "Max Drawdown": "-12.4%",
                "CAGR": "24.5%",
                "Win Rate": "58.2%",
                "Profit Factor": 1.6
            }
        }
        
        print(f"[{job_id}] Backtest completed. Results: {json.dumps(result['metrics'])}")
        return result

# Singleton instance exported for fastapi background task usage
runner = LeanRunner()
