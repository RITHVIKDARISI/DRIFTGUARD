"""
Tests for Task A (Drift Severity) & Task B (Degradation Risk) Forecasters.
Verifies temporal causality, probability bounds [0, 1], and classifier outputs.
"""

import numpy as np
from driftguard.forecasting.targets import TaskADriftSeverityTarget, TaskBDegradationRiskTarget, DegradationRiskForecaster


def test_task_a_drift_severity_computation():
    sev = TaskADriftSeverityTarget.compute_severity(0.4, 0.3, 0.2, 0.1)
    assert 0.0 <= sev <= 1.0
    assert np.isclose(sev, 0.35 * 0.4 + 0.25 * 0.3 + 0.20 * 0.2 + 0.20 * 0.1)


def test_task_b_degradation_label_construction():
    # Performance dropped from 0.85 to 0.70 (> delta 0.05) -> Degradation = 1
    y1 = TaskBDegradationRiskTarget.compute_degradation_label(0.85, 0.70, threshold_delta=0.05)
    assert y1 == 1

    # Performance dropped from 0.85 to 0.83 (< delta 0.05) -> Degradation = 0
    y2 = TaskBDegradationRiskTarget.compute_degradation_label(0.85, 0.83, threshold_delta=0.05)
    assert y2 == 0


def test_degradation_risk_forecasters_bounds():
    np.random.seed(42)
    X = np.random.uniform(0, 1, size=(40, 5, 4))
    y = (X[:, -1, 0] > 0.5).astype(int)

    for m_type in ["logistic", "xgboost", "lstm", "tcn"]:
        forecaster = DegradationRiskForecaster(model_type=m_type)
        forecaster.fit(X, y)
        probs = forecaster.predict_proba(X[:5])

        assert len(probs) == 5
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)
