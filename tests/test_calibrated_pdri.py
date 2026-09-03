"""
Unit Tests for CalibratedPDRI and LegacyHeuristicPDRI.
"""

import numpy as np
from driftguard.pdri.legacy_heuristic import LegacyHeuristicPDRI
from driftguard.pdri.calibrated_pdri import CalibratedPDRI


def test_legacy_heuristic_pdri():
    legacy = LegacyHeuristicPDRI()
    res = legacy.compute_pdri(0.5, 0.4, 0.3, 0.2, 0.1, 0.8, 0.2, 0.6)
    assert 0.0 <= res["pdri_score"] <= 1.0
    assert res["risk_band"] in ["LOW", "MEDIUM", "HIGH"]


def test_calibrated_pdri_fitting_and_ece():
    np.random.seed(42)
    N = 60
    X = np.random.uniform(0, 1, size=(N, 12))
    # Simulated ground truth degradation
    y = ((X[:, 0] * 0.4 + X[:, 2] * 0.3 + X[:, 8] * 0.3) > 0.45).astype(int)

    X_train, y_train = X[:40], y[:40]
    X_val, y_val = X[40:], y[40:]

    calib = CalibratedPDRI(base_estimator="logistic", calibration_method="sigmoid")
    calib.fit_and_calibrate(X_train, y_train, X_val, y_val)

    probs = calib.estimate_risk_probability(X_val)
    assert len(probs) == 20
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)

    metrics = CalibratedPDRI.compute_calibration_metrics(y_val, probs, n_bins=5)
    assert "brier_score" in metrics
    assert "ece" in metrics
    assert "auc_roc" in metrics
    assert "auprc" in metrics
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
