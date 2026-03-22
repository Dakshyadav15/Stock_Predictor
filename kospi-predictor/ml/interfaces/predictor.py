from abc import ABC, abstractmethod
import numpy as np

class IPredictor(ABC):
    @abstractmethod
    def predict(self, features: np.ndarray) -> dict:
        """Returns: {'signal': 'UP'|'DOWN'|'NEUTRAL', 'confidence': float}"""
        pass

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        pass
