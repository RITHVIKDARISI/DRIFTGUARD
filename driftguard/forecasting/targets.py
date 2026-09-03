"""
Forecasting Target Construction & Probabilistic Degradation Risk Estimators.
Implements:
- Task A: Drift Severity Regression Target (D_{t,H})
- Task B: Performance Degradation Classification Target (y_{t,H})
- DegradationRiskForecaster: Probabilistic classifiers (Logistic, XGBoost, LSTM, TCN) producing degradation_risk_probability in [0, 1].
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import xgboost as xgb

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TaskADriftSeverityTarget:
    """Builds multi-metric composite drift severity regression target."""

    @staticmethod
    def compute_severity(
        ks: float,
        psi: float,
        mmd: float,
        wasserstein: float,
        weights: Tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20)
    ) -> float:
        w1, w2, w3, w4 = weights
        return float(np.clip(w1 * ks + w2 * psi + w3 * mmd + w4 * wasserstein, 0.0, 1.0))


class TaskBDegradationRiskTarget:
    """Builds performance degradation binary classification target from temporal windows."""

    @staticmethod
    def compute_degradation_label(
        ref_metric: float,
        future_metric: float,
        threshold_delta: float = 0.05,
        metric_direction: str = "higher_is_better"
    ) -> int:
        """
        Calculates y_{t,H} = 1 if performance degrades by more than delta.
        For F1/accuracy/AUC (higher is better): M_ref - M_{t+H} > delta
        For RMSE/MAE (lower is better): M_{t+H} - M_ref > delta
        """
        if metric_direction == "higher_is_better":
            degraded = (ref_metric - future_metric) > threshold_delta
        else:
            degraded = (future_metric - ref_metric) > threshold_delta
        return 1 if degraded else 0


class DegradationRiskForecaster:
    """Probabilistic classifier estimating P(performance degradation within horizon H | Z_{t-L:t})."""

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type.lower()
        self.model = None
        self.is_fitted = False

    def _prepare_2d(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 3:
            # Flatten or take last step
            return X.reshape(X.shape[0], -1)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray):
        y = np.asarray(y, dtype=int)
        if len(X) < 2 or len(np.unique(y)) < 2:
            self.is_fitted = False
            self.model = None
            return

        if self.model_type == "logistic":
            X_2d = self._prepare_2d(X)
            self.model = LogisticRegression(max_iter=500, random_state=42)
            self.model.fit(X_2d, y)
            self.is_fitted = True

        elif self.model_type == "xgboost":
            X_2d = self._prepare_2d(X)
            self.model = xgb.XGBClassifier(
                n_estimators=30,
                max_depth=3,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=42
            )
            self.model.fit(X_2d, y)
            self.is_fitted = True

        elif self.model_type in ["lstm", "tcn"] and HAS_TORCH:
            input_dim = X.shape[2] if X.ndim == 3 else (X.shape[1] if X.ndim == 2 else 4)
            hidden_dim = 16
            
            if self.model_type == "lstm":
                class LSTMClassifier(nn.Module):
                    def __init__(self, in_d, h_d):
                        super().__init__()
                        self.lstm = nn.LSTM(in_d, h_d, batch_first=True)
                        self.fc = nn.Linear(h_d, 1)
                    def forward(self, x):
                        out, _ = self.lstm(x)
                        return torch.sigmoid(self.fc(out[:, -1, :]))
                self.model = LSTMClassifier(input_dim, hidden_dim)
            else:
                class TCNClassifier(nn.Module):
                    def __init__(self, in_d, h_d):
                        super().__init__()
                        self.conv = nn.Conv1d(in_d, h_d, kernel_size=2, padding=1)
                        self.fc = nn.Linear(h_d, 1)
                    def forward(self, x):
                        # x: (B, L, C) -> (B, C, L)
                        x = x.transpose(1, 2)
                        h = torch.relu(self.conv(x)[:, :, :x.shape[2]])
                        out = h[:, :, -1]
                        return torch.sigmoid(self.fc(out))
                self.model = TCNClassifier(input_dim, hidden_dim)

            X_tensor = torch.tensor(X, dtype=torch.float32)
            if X_tensor.dim() == 2:
                X_tensor = X_tensor.unsqueeze(1)
            y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.02)
            criterion = nn.BCELoss()

            self.model.train()
            for _ in range(40):
                optimizer.zero_grad()
                preds = self.model(X_tensor)
                loss = criterion(preds, y_tensor)
                loss.backward()
                optimizer.step()

            self.is_fitted = True
        else:
            # Fallback Logistic
            X_2d = self._prepare_2d(X)
            self.model = LogisticRegression(max_iter=500, random_state=42)
            self.model.fit(X_2d, y)
            self.is_fitted = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns degradation_risk_probability in [0, 1]."""
        if not self.is_fitted or self.model is None:
            # Unfitted baseline heuristic: map feature mean to [0, 1]
            return np.full((len(X),), 0.5)

        if self.model_type in ["logistic", "xgboost"] or not HAS_TORCH:
            X_2d = self._prepare_2d(X)
            probs = self.model.predict_proba(X_2d)[:, 1]
            return np.clip(probs, 0.0, 1.0)
        else:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.tensor(X, dtype=torch.float32)
                if X_tensor.dim() == 2:
                    X_tensor = X_tensor.unsqueeze(1)
                preds = self.model(X_tensor).squeeze(-1).numpy()
                return np.clip(preds, 0.0, 1.0)
