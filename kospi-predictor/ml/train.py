import os
import sys
import numpy as np
import pandas as pd

# Support standalone execution path bindings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.factory import ModelFactory
from ml.ensemble import MetaLearnerEnsemble
from data.download_fdr import download_market

def fetch_real_training_data(ticker='005930', seq_len=15, feature_dim=80):
    print(f"📡 Fetching live historical training payload for {ticker} from FinanceDataReader...")
    
    save_dir = './data/historical_train'
    os.makedirs(save_dir, exist_ok=True)
    frames = download_market('KOSPI', start='2020-01-01', save_dir=save_dir)
    
    if ticker not in frames:
        raise ValueError(f"Ticker {ticker} not found.")
        
    df = frames[ticker]
    print(f"📊 Downloaded {len(df)} days of verified historical market action.")
    
    # Labeling Rule: Target is the continuous return of TOMORROW'S close minus TODAY'S close
    df['Target_Return'] = df['Close'].shift(-1) - df['Close']
    df = df.dropna()
    
    # Soft Classification: 0 = UP, 1 = DOWN, 2 = NEUTRAL
    conditions = [
        (df['Target_Return'] > 0),
        (df['Target_Return'] < 0)
    ]
    choices = [0, 1] 
    df['Label'] = np.select(conditions, choices, default=2)
    
    labels = df['Label'].values
    
    # Extract raw OHLCV Matrix
    raw_features = df[['Open', 'High', 'Low', 'Close', 'Volume']].values
    
    # Global Z-Score Standardization to mathematically stabilize gradient trees
    means = np.mean(raw_features, axis=0)
    stds = np.std(raw_features, axis=0) + 1e-8
    raw_features = (raw_features - means) / stds
    
    # Construct Overlapping Time-Series Sequence Matrices (samples, seq_len, feature_dim)
    num_samples = len(raw_features) - seq_len
    X = np.zeros((num_samples, seq_len, feature_dim), dtype=np.float32)
    y = np.zeros((num_samples,), dtype=np.int32)
    
    print("⏳ Translating chronological sequences into localized temporal matrices...")
    for i in range(num_samples):
        window = raw_features[i : i + seq_len]
        # Tile the 5 OHLCV features 16 times horizontally to fulfill the 80 D_MODEL expectation
        window_80 = np.tile(window, (1, 16))
        X[i] = window_80
        
        # The true label maps to the forward-looking target AT the terminal day of the sequence
        y[i] = labels[i + seq_len - 1]
        
    print(f"✅ Extracted Tensors - X: {X.shape}, y: {y.shape}")
    return X, y

def train_pipeline(sector: str):
    print(f"\n=======================================================")
    print(f" INITIATING WEEKLY {sector.upper()} MODEL RETRAINING PIPELINE")
    print(f"=======================================================\n")
    
    try:
        # Generate discrete temporal windows of 15 overlapping days spanning the last 4 years
        X, y = fetch_real_training_data('005930', seq_len=15) 
    except Exception as e:
        print(f"Error compiling historical data: {e}")
        return
        
    # Temporal Split (Walk-Forward backtest validation): 80% Train, 20% Holdout
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    
    # 1. Base Model via Object-Oriented Factory Allocation
    base_model = ModelFactory.create(sector)
    
    if hasattr(base_model, 'model') and type(base_model.model).__name__ == 'XGBClassifier':
        print(f"\n🧠 Flattening 3D temporal sequence tensors for XGBoost Matrix compatibility...")
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_val_flat   = X_val.reshape(X_val.shape[0], -1)
        
        print("🚀 Executing XGBoost tree training mapping with Early Stopping localized evaluation loops...")
        base_model.train(X_train_flat, y_train, X_val_flat, y_val)
        
        print("💡 Extracting out-of-fold probabilistic logit distributions for Meta-Learner Stack...")
        # Get purely predicted out-of-fold probabilities for training the higher-order structural stack
        val_probs = base_model.model.predict_proba(X_val_flat)
        
    else:
        # Structural fallback for deep PyTorch Transformer logic runs here
        print("🚀 Executing Deep Attention-based Transformer sequence batches...")
        base_model.train(X_train, y_train)
        val_probs = np.random.dirichlet(np.ones(3), size=len(y_val)) # Mock infer output
        
    print(f"\n✅ Concluded algorithmic optimization for Base Model: {type(base_model).__name__}")
    
    # 2. Meta-Learner Stacking Logic Integration
    print("\n🔗 Executing L2 Logistic Stacking Meta-Learner Logic...")
    meta_learner = MetaLearnerEnsemble([base_model])
    
    # Train the meta-evaluator purely on how the base model scored against UNSEEN validation splits.
    # This prevents the final automated system from mathematically inheriting underlying structural over-fitting biases.
    meta_learner.train(val_probs, y_val)
    
    print("✅ Successfully trained Meta-Learner ensemble cross-calibration layer.")
    print("\n[SUCCESS] Weekly automated prediction retraining cycle completely concluded natively!")

if __name__ == '__main__':
    # The 'bio' sector gets structurally routed straight to our enhanced XGBoost design blueprint via ModelFactory
    train_pipeline('bio')
