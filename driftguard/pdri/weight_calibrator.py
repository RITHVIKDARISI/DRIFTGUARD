"""
PDRI Weight Calibration Engine (Logistic Regression, Gradient Boosting, Neural Net).
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
import xgboost as xgb


class PDRIWeightCalibrator:
    """Calibrates PDRI sub-signal weights empirical against historical performance degradation targets."""

    def __init__(self, model_type: str = "logistic"):
        self.model_type = model_type.lower()
        self.calibrated_weights = None

    def calibrate(self, sub_signals_matrix: np.ndarray, degradation_labels: np.ndarray) -> np.ndarray:
        """Fits sub-signal matrix (N x 8) against binary performance degradation label."""
        if len(sub_signals_matrix) < 5 or len(np.unique(degradation_labels)) < 2:
            # Equal weight fallback
            self.calibrated_weights = np.ones(8) / 8.0
            return self.calibrated_weights

        if self.model_type == "logistic":
            clf = LogisticRegression(fit_intercept=False, max_iter=200)
            clf.fit(sub_signals_matrix, degradation_labels)
            coefs = np.maximum(clf.coef_[0], 0.01)
            self.calibrated_weights = coefs / np.sum(coefs)
        else:
            gbm = xgb.XGBClassifier(n_estimators=30, max_depth=2, random_state=42)
            gbm.fit(sub_signals_matrix, degradation_labels)
            imps = gbm.feature_importances_ + 0.01
            self.calibrated_weights = imps / np.sum(imps)

        return self.calibrated_weights
