"""
Explanation Drift Score (EDS) Engine.
Tracks SHAP value distribution shift, feature importance ranking correlation, and attribution variance.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
import shap


class SHAPExplanationTracker:
    """Computes Explanation Drift Score (EDS) by monitoring SHAP attribution shifts."""

    def __init__(self, model: Any, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.reference_shap_values: Optional[np.ndarray] = None

    def _compute_shap_values(self, df: pd.DataFrame, max_samples: int = 200) -> Tuple[np.ndarray, bool]:
        X = df[self.feature_names] if set(self.feature_names).issubset(df.columns) else df.drop(columns=["target"], errors="ignore")
        if len(X) > max_samples:
            idx = np.random.choice(len(X), max_samples, replace=False)
            X = X.iloc[idx]

        try:
            explainer = shap.TreeExplainer(self.model)
            shap_vals = explainer.shap_values(X)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
            return np.array(shap_vals), False
        except Exception as e:
            import sys
            import logging
            logger = logging.getLogger("driftguard.eds")
            logger.warning(f"TreeExplainer failed; falling back to linear SHAP approximation: {e}")
            print(f"[WARNING] SHAP TreeExplainer failed! Falling back to linear SHAP approximation: {e}", file=sys.stderr)
            # Fallback approximation for linear/general estimators
            X_vals = X.values
            means = np.mean(X_vals, axis=0)
            return (X_vals - means) * 0.1, True

    def set_reference_explanations(self, reference_df: pd.DataFrame):
        self.reference_shap_values, _ = self._compute_shap_values(reference_df)

    def compute_eds(self, current_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates Explanation Drift Score (EDS) and feature breakdown."""
        if self.reference_shap_values is None:
            self.set_reference_explanations(current_df)

        cur_shap, is_fallback = self._compute_shap_values(current_df)
        ref_shap = self.reference_shap_values

        n_features = min(ref_shap.shape[1], cur_shap.shape[1])
        w_dists = []
        ref_importances = np.mean(np.abs(ref_shap), axis=0)[:n_features]
        cur_importances = np.mean(np.abs(cur_shap), axis=0)[:n_features]

        feature_shifts = {}
        for j in range(n_features):
            w_dist = wasserstein_distance(ref_shap[:, j], cur_shap[:, j])
            w_dists.append(w_dist)
            feature_name = self.feature_names[j] if j < len(self.feature_names) else f"feature_{j}"
            feature_shifts[feature_name] = float(w_dist)

        mean_w_dist = float(np.mean(w_dists)) if w_dists else 0.0

        # Rank correlation (Spearman rho)
        corr, _ = spearmanr(ref_importances, cur_importances)
        rank_correlation = float(corr) if not np.isnan(corr) else 1.0
        rank_instability = float(np.clip(1.0 - rank_correlation, 0.0, 1.0))

        # Normalized EDS calculation
        eds_score = float(np.clip(0.6 * (mean_w_dist / 0.5) + 0.4 * rank_instability, 0.0, 1.0))

        # Top drifting features
        sorted_features = sorted(feature_shifts.items(), key=lambda item: item[1], reverse=True)

        return {
            "eds_score": eds_score,
            "mean_shap_wasserstein": mean_w_dist,
            "rank_correlation": rank_correlation,
            "top_drifting_features": sorted_features[:5],
            "feature_shap_shifts": feature_shifts,
            "is_shap_fallback": is_fallback
        }
