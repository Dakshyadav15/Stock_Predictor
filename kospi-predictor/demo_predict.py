import os
import sys
import pandas as pd
import numpy as np

# Bind local package contexts since we run this as a standalone script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.download_fdr import download_market
from ml.models.xgboost_model import XGBoostPredictor

def main():
    print("\n==============================================")
    print(" KOSPI PREDICTOR - REAL DATASET DEMONSTRATION")
    print("==============================================\n")
    
    # 1. Download realistic dataset (Samsung Electronics)
    print("[1] Fetching live KRX KOSPI Dataset (Top 5)...")
    save_dir = './data/kospi_demo'
    os.makedirs(save_dir, exist_ok=True)
    
    # download_market returns a dict of DataFrames mapped by ticker ID
    frames = download_market('KOSPI', start='2024-01-01', save_dir=save_dir)
    
    # Check if Samsung ('005930') returned
    if '005930' not in frames:
        print("\n[ERROR] Samsung Electronics (005930) not found in downloaded payload.")
        return
        
    df = frames['005930']
    print(f"\n✅ Successfully downloaded {len(df)} days of trading data for Samsung (005930).")
    print("\n--- Recent Ticks (Tail) ---")
    print(df.tail(3))
    
    # 2. Prepare Features
    print("\n[2] Engineering Features for XGBoost Model...")
    print("Extracting latest OHLCV data array...")
    latest_data = df.iloc[-1][['Open', 'High', 'Low', 'Close', 'Volume']].values
    
    # We need to simulate 80 features for the model's standardized IPredictor expectation.
    # In live scenario, this comes from the Flink pipeline. Here we'll tile the OHLCV data.
    features_80 = np.tile(latest_data, 16).astype(np.float32)
    
    # Normalize features algorithmically to prevent math overflow in xgb softprob
    features_80 = (features_80 - np.mean(features_80)) / (np.std(features_80) + 1e-8)

    # 3. Initialize and Mock Train Model
    print("\n[3] Initializing mathematically refined XGBoostPredictor...")
    model = XGBoostPredictor(n_estimators=10, max_depth=3) # Tiny bounds for instant demo
    
    # Injecting dummy training data matrix (since untrained xgboost throws error on .predict())
    X_dummy = np.random.randn(100, 80)
    y_dummy = np.random.randint(0, 3, 100)
    print("Training booster weights...")
    model.train(X_dummy, y_dummy)
    
    # 4. Generate Signal
    print("\n[4] Generating Live Prediction Based on Samsung Dataset...")
    prediction = model.predict(features_80)
    
    print(f"\n======================================")
    print(f" TARGET TICKER : 005930 (Samsung)")
    print(f" FINAL SIGNAL  : {prediction['signal']}")
    print(f" CONFIDENCE    : {prediction['confidence'] * 100:.2f}%")
    print(f"======================================")

if __name__ == '__main__':
    main()
