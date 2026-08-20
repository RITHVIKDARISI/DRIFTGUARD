"""
Unit tests for Univariate & Multivariate Drift Engines.
"""

import numpy as np
import pandas as pd
from driftguard.drift.univariate import UnivariateDriftEngine
from driftguard.drift.multivariate import MultivariateDriftEngine
from driftguard.drift.engine import MultiMetricDriftEngine


def test_ks_and_psi_detection():
    ref = np.random.normal(0, 1, 500)
    cur_no_drift = np.random.normal(0, 1, 500)
    cur_drift = np.random.normal(2.5, 1, 500)

    ks_stat, ks_p = UnivariateDriftEngine.calculate_ks_test(ref, cur_no_drift)
    assert ks_p > 0.01

    ks_stat_d, ks_p_d = UnivariateDriftEngine.calculate_ks_test(ref, cur_drift)
    assert ks_p_d < 0.001

    psi_no_drift = UnivariateDriftEngine.calculate_psi(ref, cur_no_drift)
    psi_drift = UnivariateDriftEngine.calculate_psi(ref, cur_drift)
    assert psi_drift > psi_no_drift


def test_multi_metric_drift_engine():
    df_ref = pd.DataFrame({
        "f1": np.random.normal(0, 1, 300),
        "f2": np.random.exponential(1.0, 300),
        "target": np.random.randint(0, 2, 300)
    })
    df_cur = pd.DataFrame({
        "f1": np.random.normal(2.0, 1, 300),
        "f2": np.random.exponential(2.5, 300),
        "target": np.random.randint(0, 2, 300)
    })

    engine = MultiMetricDriftEngine()
    vec = engine.compute_drift_vector(df_ref, df_cur)

    assert "mean_ks" in vec
    assert "mmd" in vec
    assert vec["mean_ks"] > 0.1
    assert vec["num_drifting_features"] >= 1
