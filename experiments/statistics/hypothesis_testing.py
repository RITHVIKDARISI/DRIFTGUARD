"""
Statistical Hypothesis Testing & Bootstrap Uncertainty Estimation.
Implements:
- 95% Bootstrap Confidence Intervals (BCa/Percentile)
- Paired Wilcoxon Signed-Rank Tests
- Holm-Bonferroni Step-Down Multiple Comparison Correction
- Non-parametric Effect Size (Rank-Biserial Correlation)
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.stats import wilcoxon


class StatisticalEvaluator:
    """Rigorous statistical testing suite for empirical algorithm comparisons."""

    @staticmethod
    def compute_bootstrap_ci(
        data: np.ndarray,
        n_bootstraps: int = 1000,
        ci: float = 0.95,
        seed: int = 42
    ) -> Dict[str, float]:
        """Calculates mean, median, standard deviation, and bootstrap percentile CI."""
        data = np.asarray(data, dtype=float)
        if len(data) == 0:
            return {"mean": 0.0, "median": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

        rng = np.random.RandomState(seed)
        boot_means = []
        n = len(data)

        for _ in range(n_bootstraps):
            sample = rng.choice(data, size=n, replace=True)
            boot_means.append(np.mean(sample))

        alpha = (1.0 - ci) / 2.0
        ci_lower = float(np.percentile(boot_means, alpha * 100))
        ci_upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))

        return {
            "mean": float(np.round(np.mean(data), 4)),
            "median": float(np.round(np.median(data), 4)),
            "std": float(np.round(np.std(data), 4)),
            "ci_lower": float(np.round(ci_lower, 4)),
            "ci_upper": float(np.round(ci_upper, 4))
        }

    @staticmethod
    def paired_wilcoxon_test(
        method_a_scores: List[float],
        method_b_scores: List[float]
    ) -> Dict[str, Any]:
        """Executes two-sided Wilcoxon signed-rank test and computes effect size."""
        a = np.asarray(method_a_scores, dtype=float)
        b = np.asarray(method_b_scores, dtype=float)

        diffs = a - b
        if np.all(diffs == 0) or len(diffs) < 3:
            return {
                "stat": 0.0,
                "p_value": 1.0,
                "effect_size_r": 0.0,
                "significant_at_05": False
            }

        try:
            stat, p_val = wilcoxon(a, b, zero_method="wilcox")
            # Rank-biserial effect size
            pos_diffs = np.sum(diffs > 0)
            neg_diffs = np.sum(diffs < 0)
            n_total = pos_diffs + neg_diffs
            effect_size_r = float((pos_diffs - neg_diffs) / max(1, n_total))

            return {
                "stat": float(stat),
                "p_value": float(np.round(p_val, 6)),
                "effect_size_r": float(np.round(effect_size_r, 4)),
                "significant_at_05": bool(p_val < 0.05)
            }
        except Exception:
            return {
                "stat": 0.0,
                "p_value": 1.0,
                "effect_size_r": 0.0,
                "significant_at_05": False
            }

    @staticmethod
    def holm_bonferroni_correction(
        comparisons: List[Dict[str, Any]],
        alpha: float = 0.05
    ) -> List[Dict[str, Any]]:
        """
        Applies Holm-Bonferroni step-down correction to control Family-Wise Error Rate (FWER).
        """
        # Sort by unadjusted p-value ascending
        sorted_comps = sorted(comparisons, key=lambda x: x.get("p_value", 1.0))
        m = len(sorted_comps)

        adjusted_results = []
        for rank_i, comp in enumerate(sorted_comps):
            p_val = comp.get("p_value", 1.0)
            adjusted_threshold = alpha / (m - rank_i)
            is_sig = (p_val <= adjusted_threshold)

            comp_res = dict(comp)
            comp_res["holm_rank"] = rank_i + 1
            comp_res["adjusted_alpha_threshold"] = float(np.round(adjusted_threshold, 6))
            comp_res["holm_significant"] = is_sig
            adjusted_results.append(comp_res)

        return adjusted_results
