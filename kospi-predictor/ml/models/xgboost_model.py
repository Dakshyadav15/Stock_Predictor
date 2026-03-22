import xgboost as xgb
import numpy as np
from ..interfaces.predictor import IPredictor

class XGBoostPredictor(IPredictor):
    def __init__(self, n_estimators=1000, max_depth=5, eta=0.01, subsample=0.7, colsample_bytree=0.8):
        """
        Mathematically refined XGBoost for financial time-series.
        - Dropped eta to 0.01 for finer gradient steps.
        - Increased estimators to 1000 with early stopping expected.
        - Added colsample_bytree to resist overfitting on correlated financial features.
        """
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=eta,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            objective='multi:softprob',
            eval_metric='mlogloss',
            tree_method='hist', # Faster binning algorithm for dense feature sets
            num_class=3
        )
        self.labels = ['UP', 'DOWN', 'NEUTRAL']

    def predict(self, features: np.ndarray) -> dict:
        if features.ndim == 1:
             features = features.reshape(1, -1)
             
        probs = self.model.predict_proba(features)[0]
        idx = np.argmax(probs)
        return {'signal': self.labels[idx], 'confidence': round(float(probs[idx]), 4)}

    def train(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> None:
        # Added Validation support for Walk-Forward backtesting
        if X_val is not None and y_val is not None:
             self.model.fit(X, y, eval_set=[(X_val, y_val)], early_stopping_rounds=50, verbose=False)
        else:
             self.model.fit(X, y)

    def save(self, path: str) -> None:
        self.model.save_model(path)

    def get_feature_importance(self):
        """Returns mathematical gain of each node split for interpretability."""
        return self.model.feature_importances_
