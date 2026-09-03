"""
Unit Tests for StatisticalEvaluator (Bootstrap CIs, Wilcoxon, Holm-Bonferroni).
"""

import numpy as np
from experiments.statistics.hypothesis_testing import StatisticalEvaluator


def test_bootstrap_ci():
    data = np.array([0.90, 0.92, 0.89, 0.95, 0.93, 0.91, 0.94])
    ci_res = StatisticalEvaluator.compute_bootstrap_ci(data, n_bootstraps=500, ci=0.95)
    assert 0.85 <= ci_res["mean"] <= 0.98
    assert ci_res["ci_lower"] <= ci_res["mean"] <= ci_res["ci_upper"]


def test_paired_wilcoxon_and_holm_bonferroni():
    a = [0.94, 0.92, 0.95, 0.93, 0.96, 0.91]
    b = [0.75, 0.78, 0.72, 0.80, 0.74, 0.77]
    c = [0.76, 0.79, 0.73, 0.81, 0.75, 0.78]

    res_ab = StatisticalEvaluator.paired_wilcoxon_test(a, b)
    res_ac = StatisticalEvaluator.paired_wilcoxon_test(a, c)

    assert "p_value" in res_ab
    assert "effect_size_r" in res_ab

    corrected = StatisticalEvaluator.holm_bonferroni_correction([res_ab, res_ac], alpha=0.05)
    assert len(corrected) == 2
    assert "holm_significant" in corrected[0]
    assert "adjusted_alpha_threshold" in corrected[0]
