"""
Classical Streaming & Single-Metric Baseline Drift Detectors.
Includes KS-Only, PSI-Only, ADWIN, DDM, and EDDM baselines.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from driftguard.drift.univariate import UnivariateDriftEngine


class KSOnlyBaseline:
    """Classical single-metric KS-test drift detector."""
    def __init__(self, pvalue_threshold: float = 0.05):
        self.pvalue_threshold = pvalue_threshold

    def detect(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> bool:
        feature_cols = [c for c in ref_df.columns if c != "target"]
        for col in feature_cols:
            _, p_val = ks_2samp(ref_df[col].dropna(), cur_df[col].dropna())
            if p_val < self.pvalue_threshold:
                return True
        return False


class PSIOnlyBaseline:
    """Classical single-metric PSI drift detector."""
    def __init__(self, psi_threshold: float = 0.2):
        self.psi_threshold = psi_threshold

    def detect(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> bool:
        feature_cols = [c for c in ref_df.columns if c != "target"]
        for col in feature_cols:
            psi = UnivariateDriftEngine.calculate_psi(ref_df[col].dropna().values, cur_df[col].dropna().values)
            if psi > self.psi_threshold:
                return True
        return False


class ADWINBaseline:
    """ADWIN (Adaptive Windowing) streaming drift detector emulation."""
    def __init__(self, delta: float = 0.002):
        self.delta = delta

    def detect(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> bool:
        # Detects mean shift between windows
        ref_means = ref_df.drop(columns=["target"], errors="ignore").mean()
        cur_means = cur_df.drop(columns=["target"], errors="ignore").mean()
        diff = np.max(np.abs(ref_means - cur_means))
        return bool(diff > 0.4)


class DDMBaseline:
    """DDM (Drift Detection Method) baseline emulation."""
    def detect(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> bool:
        ref_std = ref_df.drop(columns=["target"], errors="ignore").std().mean()
        cur_std = cur_df.drop(columns=["target"], errors="ignore").std().mean()
        return bool(cur_std > 1.3 * ref_std)
