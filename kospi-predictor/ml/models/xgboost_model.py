import xgboost as xgb
import numpy as np
from ..interfaces.predictor import IPredictor

class XGBoostPredictor(IPredictor):
    def __init__(self, n_estimators=1000, max_depth=5, eta=0.01, subsample=0.7, colsample_bytree=0.8):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.eta = eta
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.model = None
        self.labels = ['UP', 'DOWN', 'NEUTRAL']

    def _build_model(self, n_classes):
        if n_classes == 2:
            objective = 'binary:logistic'
            eval_metric = 'logloss'
        else:
            objective = 'multi:softprob'
            eval_metric = 'mlogloss'

        params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.eta,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective=objective,
            eval_metric=eval_metric,
            tree_method='hist',
            early_stopping_rounds=50,
        )
        if n_classes > 2:
            params['num_class'] = n_classes

        self.model = xgb.XGBClassifier(**params)

    def predict(self, features: np.ndarray) -> dict:
        if features.ndim == 1:
             features = features.reshape(1, -1)

        probs = self.model.predict_proba(features)[0]
        idx = np.argmax(probs)
        return {'signal': self.labels[idx], 'confidence': round(float(probs[idx]), 4)}

    def train(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> None:
        n_classes = len(np.unique(y))
        self._build_model(n_classes)
        self.labels = ['UP', 'DOWN', 'NEUTRAL'][:n_classes]

        if X_val is not None and y_val is not None:
             self.model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        else:
             self.model.set_params(early_stopping_rounds=None)
             self.model.fit(X, y)

    def save(self, path: str) -> None:
        self.model.save_model(path)

    def get_feature_importance(self):
        return self.model.feature_importances_
