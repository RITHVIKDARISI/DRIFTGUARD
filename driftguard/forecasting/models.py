"""
Predictive Drift Forecasting Models (XGBoost, PyTorch LSTM, PyTorch TCN, Pure Python Fallback).
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class PyTorchLSTMForecast(nn.Module):
        """LSTM sequence model for predicting future drift metrics."""
        def __init__(self, input_dim: int = 4, hidden_dim: int = 32, num_layers: int = 1):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            if out.dim() == 3:
                out = out[:, -1, :]
            return self.fc(out)

    class ChompedCausalConv1d(nn.Conv1d):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, bias=True):
            super().__init__(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=0, dilation=dilation,
                groups=groups, bias=bias)
            self.__padding = (kernel_size - 1) * dilation

        def forward(self, input):
            return super().forward(nn.functional.pad(input, (self.__padding, 0)))

    class PyTorchTCNForecast(nn.Module):
        """TCN sequence model for predicting future drift metrics."""
        def __init__(self, input_dim: int = 4, num_channels: list = [32, 32], kernel_size: int = 2, dropout: float = 0.2):
            super().__init__()
            layers = []
            num_levels = len(num_channels)
            for i in range(num_levels):
                dilation_size = 2 ** i
                in_channels = input_dim if i == 0 else num_channels[i-1]
                out_channels = num_channels[i]
                layers += [
                    ChompedCausalConv1d(in_channels, out_channels, kernel_size, dilation=dilation_size),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ]
            self.network = nn.Sequential(*layers)
            self.fc = nn.Linear(num_channels[-1], 1)

        def forward(self, x):
            # Input x shape: (Batch, Seq_Len, Input_Dim)
            # Conv1d expects shape: (Batch, Input_Dim, Seq_Len)
            x = x.transpose(1, 2)
            y = self.network(x)
            out = y[:, :, -1]
            return self.fc(out)


class DriftForecaster:
    """Multi-architecture forecaster comparing XGBoost, LSTM, and TCN for drift forecasting."""

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type.lower()
        self.model = None
        self.is_fitted = False
        self.std_error = 0.05

    def fit(self, X: np.ndarray, Y: np.ndarray):
        if len(X) < 2:
            self.is_fitted = False
            return

        if self.model_type in ["lstm", "tcn"] and HAS_TORCH:
            input_dim = X.shape[2] if X.ndim == 3 else (X.shape[1] if X.ndim == 2 else 4)
            if self.model_type == "tcn":
                self.model = PyTorchTCNForecast(input_dim=input_dim)
            else:
                self.model = PyTorchLSTMForecast(input_dim=input_dim)
                
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
            criterion = nn.MSELoss()
            
            X_tensor = torch.tensor(X, dtype=torch.float32)
            if X_tensor.dim() == 2:
                X_tensor = X_tensor.unsqueeze(1)
            Y_tensor = torch.tensor(Y, dtype=torch.float32).unsqueeze(1)

            self.model.train()
            for _ in range(50):
                optimizer.zero_grad()
                out = self.model(X_tensor)
                loss = criterion(out, Y_tensor)
                loss.backward()
                optimizer.step()
            self.is_fitted = True
        else:
            # XGBoost or Fallback. Flatten 3D sequence input to 2D for XGBoost.
            X_flat = X.reshape(X.shape[0], -1) if X.ndim == 3 else X
            self.model = xgb.XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42)
            self.model.fit(X_flat, Y)
            self.is_fitted = True

        # Calculate empirical standard error of residuals for dynamic confidence intervals
        if self.is_fitted:
            preds, _ = self.predict(X)
            residuals = Y - preds
            self.std_error = float(np.std(residuals)) if len(residuals) > 0 else 0.05
        else:
            self.std_error = 0.05

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (drift_probability_forecast, confidence_interval_half_width)."""
        if not self.is_fitted or self.model is None:
            val = float(np.mean(X)) if X.size > 0 else 0.1
            ci_half_width = 1.96 * self.std_error
            return np.array([val]), np.array([ci_half_width])

        if HAS_TORCH and isinstance(self.model, nn.Module):
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.tensor(X, dtype=torch.float32)
                if X_tensor.dim() == 2:
                    X_tensor = X_tensor.unsqueeze(1)
                preds = self.model(X_tensor).numpy().flatten()
                preds = np.clip(preds, 0.0, 1.0)
                ci_half_width = 1.96 * self.std_error
                ci = np.full_like(preds, ci_half_width)
                return preds, ci
        else:
            # XGBoost expects 2D. Flatten 3D sequence input to 2D.
            X_flat = X.reshape(X.shape[0], -1) if X.ndim == 3 else X
            preds = self.model.predict(X_flat)
            preds = np.clip(preds, 0.0, 1.0)
            ci_half_width = 1.96 * self.std_error
            ci = np.full_like(preds, ci_half_width)
            return preds, ci

    def evaluate(self, X_test: np.ndarray, Y_test: np.ndarray) -> Dict[str, float]:
        preds, _ = self.predict(X_test)
        return {
            "mae": float(mean_absolute_error(Y_test, preds)),
            "rmse": float(np.sqrt(mean_squared_error(Y_test, preds)))
        }

