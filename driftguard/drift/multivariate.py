"""
Multivariate Drift Metrics: Maximum Mean Discrepancy (MMD) & Wasserstein Distance.
"""

from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


class MultivariateDriftEngine:
    """Computes multivariate distribution shifts across feature matrices."""

    @staticmethod
    def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float = None) -> np.ndarray:
        """RBF (Gaussian) kernel computation."""
        if gamma is None:
            gamma = 1.0 / X.shape[1]
        
        # Squared Euclidean distances
        X_norm = np.sum(X ** 2, axis=1)[:, np.newaxis]
        Y_norm = np.sum(Y ** 2, axis=1)[np.newaxis, :]
        dist = X_norm + Y_norm - 2.0 * np.dot(X, Y.T)
        dist = np.maximum(dist, 0.0)
        return np.exp(-gamma * dist)

    def calculate_mmd(self, reference: np.ndarray, current: np.ndarray, max_samples: int = 500) -> float:
        """Calculates Maximum Mean Discrepancy (MMD) using RBF kernel."""
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        # Subsample for computational performance in streaming settings
        if len(reference) > max_samples:
            idx = np.random.choice(len(reference), max_samples, replace=False)
            reference = reference[idx]
        if len(current) > max_samples:
            idx = np.random.choice(len(current), max_samples, replace=False)
            current = current[idx]

        K_XX = self.rbf_kernel(reference, reference)
        K_YY = self.rbf_kernel(current, current)
        K_XY = self.rbf_kernel(reference, current)

        m = len(reference)
        n = len(current)

        mmd_sq = (np.sum(K_XX) - np.trace(K_XX)) / (m * (m - 1) + 1e-8) + \
                 (np.sum(K_YY) - np.trace(K_YY)) / (n * (n - 1) + 1e-8) - \
                 2.0 * np.sum(K_XY) / (m * n + 1e-8)

        return float(np.sqrt(max(mmd_sq, 0.0)))

    @staticmethod
    def calculate_wasserstein(reference: np.ndarray, current: np.ndarray) -> float:
        """Calculates mean Wasserstein distance across features."""
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        w_dists = []
        for i in range(reference.shape[1]):
            w = wasserstein_distance(reference[:, i], current[:, i])
            w_dists.append(w)
        return float(np.mean(w_dists))

    def analyze_multivariate(self, reference_df: pd.DataFrame, current_df: pd.DataFrame, exclude_cols: List[str] = None) -> Dict[str, float]:
        if exclude_cols is None:
            exclude_cols = ["target", "id", "timestamp"]

        cols = [c for c in reference_df.columns if c not in exclude_cols and c in current_df.columns]
        
        ref_mat = reference_df[cols].dropna().values
        cur_mat = current_df[cols].dropna().values

        # Standardize matrices for fair distance comparison
        mean = np.mean(ref_mat, axis=0)
        std = np.std(ref_mat, axis=0) + 1e-8
        ref_norm = (ref_mat - mean) / std
        cur_norm = (cur_mat - mean) / std

        mmd_score = self.calculate_mmd(ref_norm, cur_norm)
        w_score = self.calculate_wasserstein(ref_norm, cur_norm)

        return {
            "mmd": mmd_score,
            "wasserstein": w_score
        }
