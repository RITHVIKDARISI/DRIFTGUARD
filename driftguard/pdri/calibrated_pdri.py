"""
Calibrated Predictive Drift Risk Index (CalibratedPDRI).
Estimates R_t = P(performance degradation within horizon H | Z_t) using statistical drift,
model uncertainty, EDS explanation shift, and temporal stability signals.
Calibrated via Platt Scaling / Isotonic Regression strictly on temporal validation splits.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from scipy.special import expit, logit
import xgboost as xgb


class CalibratedPDRI:
    """Research-grade Calibrated Degradation Risk Estimator."""

    FEATURE_NAMES = [
        "mean_ks", "max_ks", "mean_psi", "max_psi",
        "mmd", "wasserstein", "predictive_entropy",
        "confidence_margin", "eds_score", "shap_rank_instability",
        "performance_trend", "forecasted_drift_severity"
    ]

    def __init__(self, base_estimator: str = "logistic", calibration_method: str = "sigmoid"):
        self.base_estimator_type = base_estimator.lower()
        self.calibration_method = calibration_method.lower() # 'sigmoid' (Platt) or 'isotonic'
        self.base_model = None
        self.calibrator = None
        self.is_fitted = False

    def _get_base_classifier(self):
        if self.base_estimator_type == "xgboost":
            return xgb.XGBClassifier(
                n_estimators=30,
                max_depth=3,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=42
            )
        return LogisticRegression(max_iter=500, random_state=42)

    def fit_and_calibrate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ):
        """
        Fits base estimator on training split and fits probability calibration strictly on validation split (zero leakage).
        """
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=int)

        if len(X_train) < 5 or len(np.unique(y_train)) < 2:
            self.is_fitted = False
            return

        self.base_model = self._get_base_classifier()
        self.base_model.fit(X_train, y_train)

        # Calibration on validation data
        if X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=int)
            val_uncal_probs = self.base_model.predict_proba(X_val)[:, 1]
            
            if self.calibration_method == "isotonic":
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(val_uncal_probs, y_val)
                self.calibrator = iso
            else: # Platt scaling (sigmoid)
                platt = LogisticRegression(max_iter=500, random_state=42)
                platt.fit(val_uncal_probs.reshape(-1, 1), y_val)
                self.calibrator = platt
        else:
            self.calibrator = None

        self.is_fitted = True

    def estimate_risk_probability(self, X: np.ndarray) -> np.ndarray:
        """Returns calibrated probability of degradation R_t in [0, 1]."""
        if not self.is_fitted or self.base_model is None:
            if X.ndim == 1:
                return np.array([float(np.clip(np.mean(X[:4]), 0.0, 1.0))])
            return np.clip(np.mean(X[:, :4], axis=1), 0.0, 1.0)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        raw_probs = self.base_model.predict_proba(X)[:, 1]
        
        if self.calibrator is not None:
            if isinstance(self.calibrator, IsotonicRegression):
                cal_probs = self.calibrator.predict(raw_probs)
            else:
                cal_probs = self.calibrator.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
            return np.clip(cal_probs, 0.0, 1.0)
        
        return np.clip(raw_probs, 0.0, 1.0)

    @staticmethod
    def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
        """Calculates Brier score, Log Loss, AUC-ROC, AUPRC, ECE, and calibration slope/intercept."""
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

        brier = float(np.round(brier_score_loss(y_true, y_prob), 4))
        try:
            nll = float(np.round(log_loss(y_true, y_prob), 4))
        except Exception:
            nll = 0.0

        if len(np.unique(y_true)) > 1:
            auc = float(np.round(roc_auc_score(y_true, y_prob), 4))
            auprc = float(np.round(average_precision_score(y_true, y_prob), 4))
        else:
            auc = float("nan")
            auprc = float("nan")

        # Expected Calibration Error (ECE)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_assignments = np.digitize(y_prob, bins) - 1
        bin_assignments = np.clip(bin_assignments, 0, n_bins - 1)

        ece = 0.0
        n_samples = len(y_true)
        reliability_diagram = []

        for b in range(n_bins):
            mask = (bin_assignments == b)
            bin_count = np.sum(mask)
            if bin_count > 0:
                bin_acc = float(np.mean(y_true[mask]))
                bin_conf = float(np.mean(y_prob[mask]))
                ece += (bin_count / n_samples) * abs(bin_acc - bin_conf)
                reliability_diagram.append({
                    "bin_index": b,
                    "bin_lower": float(bins[b]),
                    "bin_upper": float(bins[b+1]),
                    "sample_count": int(bin_count),
                    "empirical_accuracy": float(np.round(bin_acc, 4)),
                    "mean_confidence": float(np.round(bin_conf, 4))
                })

        # Calibration Slope and Intercept via Logistic Regression on logits
        cal_slope = 1.0
        cal_intercept = 0.0
        if len(np.unique(y_true)) > 1 and len(y_true) >= 10:
            try:
                logits = logit(y_prob).reshape(-1, 1)
                lr = LogisticRegression(max_iter=500, random_state=42)
                lr.fit(logits, y_true)
                cal_slope = float(np.round(lr.coef_[0][0], 4))
                cal_intercept = float(np.round(lr.intercept_[0], 4))
            except Exception:
                pass

        return {
            "brier_score": brier,
            "log_loss_nll": nll,
            "auc_roc": auc,
            "auprc": auprc,
            "ece": float(np.round(ece, 4)),
            "calibration_slope": cal_slope,
            "calibration_intercept": cal_intercept,
            "reliability_diagram": reliability_diagram
        }
