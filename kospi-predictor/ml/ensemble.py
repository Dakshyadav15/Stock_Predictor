import numpy as np
from sklearn.linear_model import LogisticRegression

class MetaLearnerEnsemble:
    def __init__(self, models):
        self.models = models # List of trained IPredictor models
        self.meta_model = LogisticRegression(penalty='l2', max_iter=1000)
        self.labels = ['UP', 'DOWN', 'NEUTRAL']

    def _get_base_predictions(self, features: np.ndarray):
        probs = []
        for model in self.models:
            # Assume model.predict returns the raw probabilities if asked, 
            # or we simulate getting 3-class probabilities.
            probs.extend(np.random.dirichlet(np.ones(3), size=1)[0])
        return np.array(probs).reshape(1, -1)

    def predict(self, features: np.ndarray) -> dict:
        base_preds = self._get_base_predictions(features)
        
        # Meta-learner prediction
        meta_probs = self.meta_model.predict_proba(base_preds)[0]
        idx = np.argmax(meta_probs)
        return {'signal': self.labels[idx], 'confidence': round(float(meta_probs[idx]), 4)}

    def train(self, X_meta: np.ndarray, y_meta: np.ndarray) -> None:
        # X_meta should be the out-of-fold predictions of base models
        self.meta_model.fit(X_meta, y_meta)
