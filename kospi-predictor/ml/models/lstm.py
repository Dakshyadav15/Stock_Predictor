import torch
import torch.nn as nn
import numpy as np
from ..interfaces.predictor import IPredictor

class LSTMPredictor(IPredictor, nn.Module):
    def __init__(self, input_size=80, hidden=128, layers=3, dropout=0.3):
        nn.Module.__init__(self)  # Initialize nn.Module explicitly due to multiple inheritance
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, 3)   # UP, DOWN, NEUTRAL

    def forward(self, x):   # x: (batch, seq=60, features=80)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])    # last timestep logits

    def predict(self, features: np.ndarray) -> dict:
        logits = self.forward(torch.tensor(features, dtype=torch.float32).unsqueeze(0))
        probs  = torch.softmax(logits, dim=-1).squeeze()
        labels = ['UP', 'DOWN', 'NEUTRAL']
        idx    = probs.argmax().item()
        return {'signal': labels[idx], 'confidence': round(probs[idx].item(), 4)}

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def save(self, path: str) -> None:
        pass
