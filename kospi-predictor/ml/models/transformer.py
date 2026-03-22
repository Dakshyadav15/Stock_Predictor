import torch
import torch.nn as nn
import math
import numpy as np
from ..interfaces.predictor import IPredictor

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Standard Vaswani formulation avoiding floating point precision errors
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]

class TransformerPredictor(IPredictor, nn.Module):
    def __init__(self, input_size=80, d_model=128, n_heads=8, num_layers=4, dropout=0.1):
        """
        Mathematically refined Time-Series Transformer for L2 Orderbook Depth.
        - Increased d_model to 128 and heads to 8 for capturing deeper market microstructures.
        - Added critical Positional Encoding to preserve tick sequencing.
        - Replaced naive last-timestep slice with mathematically robust Mean Pooling across sequences.
        """
        nn.Module.__init__(self)
        self.embedding = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout, 
            batch_first=True, activation='gelu'
        )
        # Layer norm for stability against explosive gradients
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.fc = nn.Linear(d_model, 3) 
        self.labels = ['UP', 'DOWN', 'NEUTRAL']

    def forward(self, x):
        # x: (batch, seq, features) -> (batch, seq, d_model)
        x = self.embedding(x)
        x = self.pos_encoder(x)
        out = self.transformer(x)
        
        # Mean pooling across sequence length instead of just taking the last step
        # This aggregates information across the entire time-window seamlessly
        out_pooled = out.mean(dim=1)
        return self.fc(out_pooled)

    def predict(self, features: np.ndarray) -> dict:
        x_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            self.eval()
            logits = self.forward(x_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze()
        
        idx = probs.argmax().item()
        return {'signal': self.labels[idx], 'confidence': round(probs[idx].item(), 4)}

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        pass 

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)
