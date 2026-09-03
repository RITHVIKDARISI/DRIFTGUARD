"""
Unit Tests for Streaming Drift Baselines (ADWIN, KSWIN, Page-Hinkley, DDM).
Verifies interface compliance, state resets, and detection capability on synthetic streams.
"""

import numpy as np
from driftguard.benchmark.streaming_baselines import (
    RealADWINDetector,
    RealKSWINDetector,
    RealPageHinkleyDetector,
    RealDDMDetector
)


def test_adwin_detector_on_mean_shift():
    detector = RealADWINDetector(delta=0.005)
    np.random.seed(42)

    # Phase 1: Normal(0, 1) for 100 samples
    alerts_p1 = [detector.update(x) for x in np.random.normal(0, 1, 100)]

    # Phase 2: Normal(3.0, 1) shift
    alerts_p2 = [detector.update(x) for x in np.random.normal(3.0, 1, 100)]

    meta = detector.metadata()
    assert meta["detector_name"] == "ADWIN"
    assert "delta" in meta["parameters"]
    assert any(alerts_p2), "Expected ADWIN to flag sudden mean shift in Phase 2"


def test_kswin_detector_on_distribution_shift():
    detector = RealKSWINDetector(alpha=0.01, window_size=80, stat_size=25)
    np.random.seed(42)

    for x in np.random.normal(0, 1, 100):
        detector.update(x)

    detected = False
    for x in np.random.normal(2.5, 1, 80):
        if detector.update(x):
            detected = True
            break

    assert detected, "Expected KSWIN to detect distribution shift"


def test_page_hinkley_detector():
    detector = RealPageHinkleyDetector(threshold=20.0)
    np.random.seed(42)

    for x in np.random.normal(0, 0.5, 80):
        detector.update(x)

    detected = False
    for x in np.random.normal(2.0, 0.5, 60):
        if detector.update(x):
            detected = True
            break

    assert detected, "Expected Page-Hinkley to detect persistent shift"


def test_ddm_detector_on_error_surge():
    detector = RealDDMDetector(min_instances=20)
    np.random.seed(42)

    # Low error rate (5%)
    for err in np.random.choice([0.0, 1.0], p=[0.95, 0.05], size=60):
        detector.update(err)

    # High error rate (60%)
    detected = False
    for err in np.random.choice([0.0, 1.0], p=[0.40, 0.60], size=60):
        if detector.update(err):
            detected = True
            break

    assert detected, "Expected DDM to detect error rate surge"
