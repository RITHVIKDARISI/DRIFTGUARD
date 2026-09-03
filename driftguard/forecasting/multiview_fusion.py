"""
Learned Multi-View Temporal Risk Fusion Model (Prompt 29).
Independently encodes:
- Statistical Distribution Drift View (Z_dist)
- Explanation / SHAP Attribution Drift View (Z_exp)
- Model Uncertainty & Calibration View (Z_unc)
Fuses representations with an interpretable soft-gating attention mechanism:
alpha_k = g_k / sum(g_j), h = sum(alpha_k * h_k), R_t = P(degradation | h)
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class PyTorchMultiViewGatedFusion(nn.Module):
        """Deep Multi-View Temporal Network with Soft Gating."""

        def __init__(
            self,
            dist_dim: int = 4,   # KS, PSI, MMD, Wasserstein
            exp_dim: int = 3,    # EDS, SHAP Wasserstein, Rank Instability
            unc_dim: int = 2,    # Entropy, Variance
            hidden_dim: int = 16
        ):
            super().__init__()
            self.dist_dim = dist_dim
            self.exp_dim = exp_dim
            self.unc_dim = unc_dim
            self.hidden_dim = hidden_dim

            # View-Specific Temporal Encoders
            self.enc_dist = nn.GRU(dist_dim, hidden_dim, batch_first=True)
            self.enc_exp = nn.GRU(exp_dim, hidden_dim, batch_first=True)
            self.enc_unc = nn.GRU(unc_dim, hidden_dim, batch_first=True)

            # Gating Networks
            self.gate_dist = nn.Linear(hidden_dim, 1)
            self.gate_exp = nn.Linear(hidden_dim, 1)
            self.gate_unc = nn.Linear(hidden_dim, 1)

            # Degradation Risk Head
            self.risk_head = nn.Sequential(
                nn.Linear(hidden_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid()
            )

        def forward(self, x_dist: torch.Tensor, x_exp: torch.Tensor, x_unc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            _, h_dist = self.enc_dist(x_dist)
            _, h_exp = self.enc_exp(x_exp)
            _, h_unc = self.enc_unc(x_unc)

            h_d = h_dist.squeeze(0)
            h_e = h_exp.squeeze(0)
            h_u = h_unc.squeeze(0)

            # Raw gates
            g_d = torch.sigmoid(self.gate_dist(h_d))
            g_e = torch.sigmoid(self.gate_exp(h_e))
            g_u = torch.sigmoid(self.gate_unc(h_u))

            # Softmax normalization across views
            gates_raw = torch.cat([g_d, g_e, g_u], dim=1)
            gate_weights = torch.softmax(gates_raw, dim=1)

            # Fused multi-view embedding
            h_fused = (
                gate_weights[:, 0:1] * h_d +
                gate_weights[:, 1:2] * h_e +
                gate_weights[:, 2:3] * h_u
            )

            risk_prob = self.risk_head(h_fused)
            return risk_prob, gate_weights
else:
    PyTorchMultiViewGatedFusion = None


class MultiViewTemporalRiskForecaster:
    """Scikit-Learn Compatible Wrapper for Multi-View Gated Risk Fusion."""

    def __init__(self, seq_len: int = 5, epochs: int = 30, lr: float = 0.01, random_state: int = 42):
        self.seq_len = seq_len
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state
        self.has_torch = HAS_TORCH
        if HAS_TORCH:
            self.model = PyTorchMultiViewGatedFusion(dist_dim=4, exp_dim=3, unc_dim=2, hidden_dim=16)
        else:
            self.model = LogisticRegression(max_iter=500, random_state=random_state)
            self.gate_weights_fixed = np.array([0.45, 0.35, 0.20])
        self.is_fitted = False

    def _split_views_numpy(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        if X.ndim == 3:
            X_last = X[:, -1, :]
        else:
            X_last = X
        z_dist = X_last[:, 0:4]
        z_exp = X_last[:, 4:7] if X_last.shape[1] >= 7 else X_last[:, :3]
        z_unc = X_last[:, 7:9] if X_last.shape[1] >= 9 else X_last[:, :2]
        return z_dist, z_exp, z_unc

    def fit(self, X: np.ndarray, y: np.ndarray):
        y = np.asarray(y, dtype=int)
        if HAS_TORCH:
            x_dist = torch.tensor(X[:, :, 0:4], dtype=torch.float32)
            x_exp = torch.tensor(X[:, :, 4:7], dtype=torch.float32)
            x_unc = torch.tensor(X[:, :, 7:9], dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

            optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
            criterion = nn.BCELoss()

            self.model.train()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                preds, _ = self.model(x_dist, x_exp, x_unc)
                loss = criterion(preds, y_t)
                loss.backward()
                optimizer.step()
        else:
            # Fit view importance and combined risk head
            z_d, z_e, z_u = self._split_views_numpy(X)
            # Weighted feature representations
            d_score = np.mean(z_d, axis=1, keepdims=True)
            e_score = np.mean(z_e, axis=1, keepdims=True)
            u_score = np.mean(z_u, axis=1, keepdims=True)
            feat_combined = np.hstack([d_score, e_score, u_score])
            if len(np.unique(y)) > 1:
                self.model.fit(feat_combined, y)
            else:
                self.model = None

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            return np.full(len(X), 0.5)

        if HAS_TORCH:
            self.model.eval()
            x_dist = torch.tensor(X[:, :, 0:4], dtype=torch.float32)
            x_exp = torch.tensor(X[:, :, 4:7], dtype=torch.float32)
            x_unc = torch.tensor(X[:, :, 7:9], dtype=torch.float32)
            with torch.no_grad():
                preds, _ = self.model(x_dist, x_exp, x_unc)
            return np.clip(preds.squeeze(1).numpy(), 0.0, 1.0)
        else:
            z_d, z_e, z_u = self._split_views_numpy(X)
            d_score = np.mean(z_d, axis=1, keepdims=True)
            e_score = np.mean(z_e, axis=1, keepdims=True)
            u_score = np.mean(z_u, axis=1, keepdims=True)
            feat_combined = np.hstack([d_score, e_score, u_score])
            if self.model is not None:
                return self.model.predict_proba(feat_combined)[:, 1]
            return np.clip(np.mean(feat_combined, axis=1), 0.0, 1.0)

    def get_view_attributions(self, X: np.ndarray) -> np.ndarray:
        """Returns normalized gate weights (alpha_dist, alpha_exp, alpha_unc) summing to 1.0."""
        N = len(X)
        if HAS_TORCH and self.is_fitted:
            self.model.eval()
            x_dist = torch.tensor(X[:, :, 0:4], dtype=torch.float32)
            x_exp = torch.tensor(X[:, :, 4:7], dtype=torch.float32)
            x_unc = torch.tensor(X[:, :, 7:9], dtype=torch.float32)
            with torch.no_grad():
                _, gates = self.model(x_dist, x_exp, x_unc)
            return gates.numpy()
        else:
            # Dynamic softmax over magnitude of each view
            z_d, z_e, z_u = self._split_views_numpy(X)
            s_d = np.mean(np.abs(z_d), axis=1) + 1e-4
            s_e = np.mean(np.abs(z_e), axis=1) + 1e-4
            s_u = np.mean(np.abs(z_u), axis=1) + 1e-4
            total = s_d + s_e + s_u
            return np.column_stack([s_d / total, s_e / total, s_u / total])
