"""
Unit Tests for Learned Multi-View Temporal Risk Fusion (Prompt 29).
"""

import numpy as np
from driftguard.forecasting.multiview_fusion import MultiViewTemporalRiskForecaster, PyTorchMultiViewGatedFusion, HAS_TORCH


def test_multiview_gated_fusion_torch():
    if not HAS_TORCH:
        return
    import torch
    torch.manual_seed(42)
    model = PyTorchMultiViewGatedFusion(dist_dim=4, exp_dim=3, unc_dim=2, hidden_dim=16)

    batch_size = 8
    seq_len = 5
    x_dist = torch.randn(batch_size, seq_len, 4)
    x_exp = torch.randn(batch_size, seq_len, 3)
    x_unc = torch.randn(batch_size, seq_len, 2)

    risk_prob, gate_weights = model(x_dist, x_exp, x_unc)

    assert risk_prob.shape == (batch_size, 1)
    assert gate_weights.shape == (batch_size, 3)
    assert torch.all(risk_prob >= 0.0)
    assert torch.all(risk_prob <= 1.0)
    assert torch.allclose(torch.sum(gate_weights, dim=1), torch.ones(batch_size), atol=1e-5)


def test_multiview_forecaster_fit_and_attribution():
    np.random.seed(42)
    N = 40
    X = np.random.uniform(0, 1, size=(N, 5, 9))
    y = ((X[:, -1, 0] * 0.4 + X[:, -1, 4] * 0.4 + X[:, -1, 7] * 0.2) > 0.45).astype(int)

    forecaster = MultiViewTemporalRiskForecaster(seq_len=5, epochs=15)
    forecaster.fit(X, y)

    probs = forecaster.predict_proba(X)
    assert len(probs) == N
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)

    attrs = forecaster.get_view_attributions(X)
    assert attrs.shape == (N, 3)
    assert np.allclose(np.sum(attrs, axis=1), np.ones(N), atol=1e-5)
