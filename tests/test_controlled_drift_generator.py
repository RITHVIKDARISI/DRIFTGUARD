"""
Unit Tests for Controlled Drift Generator Suite (12 Patterns).
"""

from driftguard.benchmark.controlled_drift_generator import ControlledDriftGenerator


def test_12_drift_patterns():
    gen = ControlledDriftGenerator(seed=42)
    patterns = [
        "covariate", "concept", "label_shift", "abrupt",
        "gradual", "incremental", "recurring", "subpopulation",
        "variance_only", "correlation_structure", "noisy_fluctuation", "recovery"
    ]

    for p in patterns:
        df, meta = gen.generate_stream(drift_type=p, n_samples=500, start_index=200, end_index=400, severity=1.0)
        assert len(df) == 500
        assert meta["drift_type"] == p
        assert meta["start_index"] == 200
        assert meta["end_index"] == 400
        assert "changes_target_function" in meta
        assert "active_drift_sample_count" in meta
