"""
Combined Multi-Metric Drift Engine producing the Current Drift Vector.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from driftguard.drift.univariate import UnivariateDriftEngine
from driftguard.drift.multivariate import MultivariateDriftEngine


class MultiMetricDriftEngine:
    """Orchestrates statistical drift measurements to output a Current Drift Vector."""

    def __init__(self, exclude_cols: Optional[List[str]] = None):
        self.univariate = UnivariateDriftEngine()
        self.multivariate = MultivariateDriftEngine()
        self.exclude_cols = exclude_cols or ["target", "id", "timestamp"]

    def compute_drift_vector(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> Dict[str, Any]:
        """Computes univariate and multivariate metrics into the Current Drift Vector."""
        uni_res = self.univariate.analyze_features(reference_df, current_df, self.exclude_cols)
        multi_res = self.multivariate.analyze_multivariate(reference_df, current_df, self.exclude_cols)

        ks_stats = [v["ks_stat"] for v in uni_res.values()]
        psi_stats = [v["psi"] for v in uni_res.values()]

        mean_ks = float(np.mean(ks_stats)) if ks_stats else 0.0
        max_ks = float(np.max(ks_stats)) if ks_stats else 0.0
        mean_psi = float(np.mean(psi_stats)) if psi_stats else 0.0
        max_psi = float(np.max(psi_stats)) if psi_stats else 0.0

        drift_vector = {
            "mean_ks": mean_ks,
            "max_ks": max_ks,
            "mean_psi": mean_psi,
            "max_psi": max_psi,
            "mmd": multi_res["mmd"],
            "wasserstein": multi_res["wasserstein"],
            "feature_breakdown": uni_res,
            "num_drifting_features": sum(1 for v in uni_res.values() if v["is_ks_drift"] or v["is_psi_drift"])
        }
        return drift_vector
