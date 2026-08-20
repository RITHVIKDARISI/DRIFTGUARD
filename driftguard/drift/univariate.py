"""
Univariate Drift Metrics: Kolmogorov-Smirnov (KS) Test & Population Stability Index (PSI).
"""

from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class UnivariateDriftEngine:
    """Computes univariate feature-level statistical drift metrics."""

    @staticmethod
    def calculate_ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
        """Calculates KS statistic and p-value between reference and current distribution."""
        if len(reference) == 0 or len(current) == 0:
            return 0.0, 1.0
        stat, p_val = ks_2samp(reference, current)
        return float(stat), float(p_val)

    @staticmethod
    def calculate_psi(reference: np.ndarray, current: np.ndarray, num_bins: int = 10) -> float:
        """Calculates Population Stability Index (PSI)."""
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        # Bin boundaries based on reference sample quantiles
        percentiles = np.linspace(0, 100, num_bins + 1)
        bins = np.percentile(reference, percentiles)
        bins = np.unique(bins) # remove duplicate edges
        if len(bins) <= 1:
            return 0.0

        bins[0] -= 1e-5
        bins[-1] += 1e-5

        ref_counts, _ = np.histogram(reference, bins=bins)
        cur_counts, _ = np.histogram(current, bins=bins)

        ref_pct = ref_counts / len(reference)
        cur_pct = cur_counts / len(current)

        # Smooth zero counts to avoid log(0) / division by 0
        ref_pct = np.where(ref_pct == 0, 1e-4, ref_pct)
        cur_pct = np.where(cur_pct == 0, 1e-4, cur_pct)

        psi_val = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi_val)

    def analyze_features(self, reference_df: pd.DataFrame, current_df: pd.DataFrame, exclude_cols: List[str] = None) -> Dict[str, Dict[str, float]]:
        if exclude_cols is None:
            exclude_cols = ["target", "id", "timestamp"]

        cols = [c for c in reference_df.columns if c not in exclude_cols and c in current_df.columns]
        results = {}

        for col in cols:
            ref_series = reference_df[col].dropna().values
            cur_series = current_df[col].dropna().values

            ks_stat, ks_p = self.calculate_ks_test(ref_series, cur_series)
            psi_val = self.calculate_psi(ref_series, cur_series)

            results[col] = {
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
                "psi": psi_val,
                "is_ks_drift": ks_p < 0.05,
                "is_psi_drift": psi_val > 0.2
            }

        return results
