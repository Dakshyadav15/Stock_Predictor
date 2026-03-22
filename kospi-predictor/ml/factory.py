from .models.lstm import LSTMPredictor
from .models.transformer import TransformerPredictor
from .models.xgboost_model import XGBoostPredictor
from .interfaces.predictor import IPredictor

class ModelFactory:
    @staticmethod
    def create(sector: str) -> IPredictor:
        mapping = {
            'finance': LSTMPredictor,
            'tech': TransformerPredictor,
            'bio': XGBoostPredictor,
            'energy': LSTMPredictor
        }
        return mapping.get(sector, XGBoostPredictor)()
