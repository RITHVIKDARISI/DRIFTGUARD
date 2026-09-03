"""
Canonical Multi-View Risk Signal Extractor (Prompt 2).
Generates genuine 12-dimensional feature representations for streaming windows:
- Distribution View: mean_ks, max_ks, mean_psi, max_psi, mmd, wasserstein
- Uncertainty View: predictive_entropy, confidence_margin
- Explanation View: eds_score, shap_rank_instability
- Temporal View: performance_trend, forecasted_drift_severity
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.eds.SHAP_tracker import SHAPExplanationTracker


RISK_FEATURES = [
    "mean_ks",
    "max_ks",
    "mean_psi",
    "max_psi",
    "mmd",
    "wasserstein",
    "predictive_entropy",
    "confidence_margin",
    "eds_score",
    "shap_rank_instability",
    "performance_trend",
    "forecasted_drift_severity"
]


class RiskSignalExtractor:
    """Extracts genuine 12-dimensional risk features from reference and streaming windows."""

    def __init__(
        self,
        ref_df: pd.DataFrame,
        downstream_model: Any,
        feature_names: Optional[List[str]] = None,
        random_state: int = 42
    ):
        self.ref_df = ref_df.copy()
        self.downstream_model = downstream_model
        self.feature_names = feature_names or [col for col in ref_df.columns if col not in ["target", "label", "timestamp"]]
        self.random_state = random_state

        self.drift_engine = MultiMetricDriftEngine()
        self.shap_tracker = SHAPExplanationTracker(
            model=downstream_model,
            feature_names=self.feature_names,
            sample_size=min(100, len(ref_df)),
            seed=random_state
        )
        self.shap_tracker.set_reference_explanations(self.ref_df)
        self.history_metrics: List[float] = []
        self.history_drift_norms: List[float] = []

    def extract_window_signals(
        self,
        cur_df: pd.DataFrame,
        delayed_metric_history: Optional[List[float]] = None
    ) -> Dict[str, float]:
        """Calculates all 12 genuine risk features for the current window."""
        df_features = cur_df[self.feature_names].copy().fillna(0.0)
        X_cur = np.nan_to_num(df_features.values, nan=0.0)

        # 1. Distribution View
        drift_vec = self.drift_engine.compute_drift_vector(self.ref_df[self.feature_names].fillna(0.0), df_features)
        mean_ks = float(drift_vec.get("mean_ks", 0.0))
        max_ks = float(drift_vec.get("max_ks", mean_ks))
        mean_psi = float(drift_vec.get("mean_psi", 0.0))
        max_psi = float(drift_vec.get("max_psi", mean_psi))
        mmd = float(drift_vec.get("mmd", 0.0))
        wasserstein = float(drift_vec.get("wasserstein", 0.0))

        # 2. Uncertainty View
        if hasattr(self.downstream_model, "predict_proba"):
            probs = self.downstream_model.predict_proba(X_cur)
            # Predictive entropy
            probs_clipped = np.clip(probs, 1e-7, 1.0)
            entropy = -np.sum(probs_clipped * np.log(probs_clipped), axis=1)
            predictive_entropy = float(np.mean(entropy))
            # Margin uncertainty: gap between top 2 probabilities
            if probs.shape[1] >= 2:
                sorted_p = np.sort(probs, axis=1)
                margin = sorted_p[:, -1] - sorted_p[:, -2]
                confidence_margin = float(1.0 - np.mean(margin)) # High value = high uncertainty
            else:
                confidence_margin = float(1.0 - np.mean(probs))
        else:
            predictive_entropy = 0.0
            confidence_margin = 0.0

        # 3. Explanation View
        eds_dict = self.shap_tracker.compute_eds(df_features)
        eds_score = float(eds_dict.get("eds_score", 0.0))
        rank_corr = float(eds_dict.get("rank_correlation", 1.0))
        shap_rank_instability = float(np.clip(1.0 - rank_corr, 0.0, 1.0))

        # 4. Temporal View
        history = delayed_metric_history if delayed_metric_history is not None else self.history_metrics
        if len(history) >= 2:
            # Strictly causal slope of recent metrics
            recent = history[-5:]
            x_steps = np.arange(len(recent))
            slope, _, _, _, _ = stats.linregress(x_steps, recent)
            performance_trend = float(slope) if not np.isnan(slope) else 0.0
        else:
            performance_trend = 0.0

        drift_norm = float(np.sqrt(mean_ks**2 + mean_psi**2 + mmd**2 + wasserstein**2))
        self.history_drift_norms.append(drift_norm)

        # Multi-metric composite severity
        forecasted_drift_severity = float(0.35 * mean_ks + 0.25 * mean_psi + 0.20 * mmd + 0.20 * wasserstein)

        return {
            "mean_ks": mean_ks,
            "max_ks": max_ks,
            "mean_psi": mean_psi,
            "max_psi": max_psi,
            "mmd": mmd,
            "wasserstein": wasserstein,
            "predictive_entropy": predictive_entropy,
            "confidence_margin": confidence_margin,
            "eds_score": eds_score,
            "shap_rank_instability": shap_rank_instability,
            "performance_trend": performance_trend,
            "forecasted_drift_severity": forecasted_drift_severity
        }

    def signals_to_array(self, signals_dict: Dict[str, float]) -> np.ndarray:
        """Converts signal dictionary to standardized numpy array aligned with RISK_FEATURES."""
        return np.array([signals_dict.get(feat, 0.0) for feat in RISK_FEATURES], dtype=float)
