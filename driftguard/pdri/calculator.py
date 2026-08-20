"""
Predictive Drift Reliability Index (PDRI) Calculation Module.
Combines statistical drift, uncertainty, historical stability, operational cost, and drift forecast into a calibrated risk score in [0, 1].
"""

from typing import Dict, Any, List, Optional
import numpy as np


class PDRICalculator:
    """Computes the Predictive Drift Reliability Index (PDRI)."""

    LOW_THRESHOLD = 0.3
    MEDIUM_THRESHOLD = 0.6

    DEFAULT_WEIGHTS = np.array([0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.15])

    def __init__(self, weights: Optional[np.ndarray] = None):
        self.weights = weights if weights is not None else self.DEFAULT_WEIGHTS
        # Normalize weights to sum to 1
        self.weights = self.weights / np.sum(self.weights)

    def compute_pdri(
        self,
        d_ks: float,
        psi: float,
        mmd: float,
        wasserstein: float,
        uncertainty: float,
        historical_stability: float,
        operational_cost_norm: float,
        forecasted_drift_prob: float
    ) -> Dict[str, Any]:
        """Calculates PDRI composite score and sub-signal contributions."""
        # Standardize/clip sub-signals into [0, 1]
        s1 = float(np.clip(d_ks, 0.0, 1.0))
        s2 = float(np.clip(psi / 0.5, 0.0, 1.0)) # PSI > 0.5 is severe
        s3 = float(np.clip(mmd / 0.8, 0.0, 1.0))
        s4 = float(np.clip(wasserstein / 2.0, 0.0, 1.0))
        s5 = float(np.clip(uncertainty / 0.2, 0.0, 1.0))
        s6 = float(np.clip(1.0 - historical_stability, 0.0, 1.0)) # 1 - H is instability
        s7 = float(np.clip(operational_cost_norm, 0.0, 1.0))
        s8 = float(np.clip(forecasted_drift_prob, 0.0, 1.0))

        sub_signals = np.array([s1, s2, s3, s4, s5, s6, s7, s8])
        pdri_score = float(np.dot(self.weights, sub_signals))
        pdri_score = float(np.clip(pdri_score, 0.0, 1.0))

        # Risk band categorization
        if pdri_score < self.LOW_THRESHOLD:
            risk_band = "LOW"
        elif pdri_score < self.MEDIUM_THRESHOLD:
            risk_band = "MEDIUM"
        else:
            risk_band = "HIGH"

        return {
            "pdri_score": pdri_score,
            "risk_band": risk_band,
            "weights": self.weights.tolist(),
            "sub_signals": {
                "d_ks": s1,
                "psi": s2,
                "mmd": s3,
                "wasserstein": s4,
                "uncertainty": s5,
                "instability": s6,
                "operational_cost": s7,
                "forecasted_drift": s8
            }
        }
