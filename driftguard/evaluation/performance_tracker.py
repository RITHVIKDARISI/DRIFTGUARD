"""
Downstream Model Performance Tracking & Degradation Label Generation Layer (Prompt 1).
Scientifically defines degradation target:
y_{t, H} = 1[ M_ref - M_{t+H} > delta ] (for classification where higher is better)
y_{t, H} = 1[ M_{t+H} - M_ref > delta ] (for regression where lower is better)
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier


class WindowPerformanceTracker:
    """Tracks downstream model performance over chronological stream windows."""

    def __init__(
        self,
        task_type: str = "classification",
        metric_name: str = "f1",
        degradation_threshold: float = 0.08,
        persistence_requirement: int = 2,
        random_state: int = 42
    ):
        self.task_type = task_type
        self.metric_name = metric_name
        self.degradation_threshold = degradation_threshold
        self.persistence_requirement = persistence_requirement
        self.random_state = random_state

        if self.task_type == "classification":
            self.downstream_model = LogisticRegression(max_iter=500, random_state=random_state)
        else:
            self.downstream_model = Ridge(random_state=random_state)

        self.reference_performance: float = 0.0
        self.is_fitted: bool = False

    def fit_reference(self, X_ref: np.ndarray, y_ref: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> float:
        """Fits downstream model and establishes reference baseline metric."""
        X_ref = np.nan_to_num(np.asarray(X_ref, dtype=float), nan=0.0)
        y_ref = np.asarray(y_ref)

        self.downstream_model.fit(X_ref, y_ref)
        self.is_fitted = True

        eval_X = X_val if X_val is not None else X_ref
        eval_y = y_val if y_val is not None else y_ref
        self.reference_performance = self.evaluate_window(eval_X, eval_y)
        return self.reference_performance

    def evaluate_window(self, X_win: np.ndarray, y_win: np.ndarray) -> float:
        """Evaluates downstream model on a specific streaming window."""
        if not self.is_fitted:
            raise RuntimeError("Downstream model must be fitted on reference data first.")

        X_win = np.nan_to_num(np.asarray(X_win, dtype=float), nan=0.0)
        y_win = np.asarray(y_win)

        if len(y_win) == 0:
            return float("nan")

        if self.task_type == "classification":
            preds = self.downstream_model.predict(X_win)
            if self.metric_name == "f1":
                # Handle binary vs multiclass
                average = "binary" if len(np.unique(y_win)) <= 2 else "macro"
                return float(f1_score(y_win, preds, average=average, zero_division=0))
            elif self.metric_name == "balanced_accuracy":
                return float(balanced_accuracy_score(y_win, preds))
            elif self.metric_name == "roc_auc":
                if hasattr(self.downstream_model, "predict_proba") and len(np.unique(y_win)) == 2:
                    probs = self.downstream_model.predict_proba(X_win)[:, 1]
                    return float(roc_auc_score(y_win, probs))
                return float(balanced_accuracy_score(y_win, preds))
            else:
                return float(np.mean(preds == y_win))
        else:
            preds = self.downstream_model.predict(X_win)
            if self.metric_name == "mae":
                return float(mean_absolute_error(y_win, preds))
            elif self.metric_name == "rmse":
                return float(np.sqrt(mean_squared_error(y_win, preds)))
            else:
                return float(mean_absolute_error(y_win, preds))

    def build_future_degradation_labels(
        self,
        window_metrics: List[float],
        forecast_horizon: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Constructs true future degradation labels y_{t, H} across chronological stream windows.
        Returns:
            deltas: Array of performance deltas (M_ref - M_{t+H})
            labels: Array of binary degradation indicators (1 if delta > threshold else 0)
            onset_step: Index of first persistent degradation onset or None
        """
        N = len(window_metrics)
        deltas = np.zeros(N)
        labels = np.zeros(N, dtype=int)

        for t in range(N):
            target_idx = t + forecast_horizon
            if target_idx < N:
                m_future = window_metrics[target_idx]
                if np.isnan(m_future):
                    deltas[t] = 0.0
                    labels[t] = 0
                else:
                    if self.task_type == "classification":
                        # Higher is better: degradation is drop in score
                        delta = self.reference_performance - m_future
                    else:
                        # Lower is better: degradation is increase in error
                        delta = m_future - self.reference_performance
                    deltas[t] = delta
                    labels[t] = 1 if delta > self.degradation_threshold else 0
            else:
                deltas[t] = 0.0
                labels[t] = 0

        # Find first persistent degradation onset t_deg
        onset_step = None
        consecutive = 0
        for t, m in enumerate(window_metrics):
            if np.isnan(m):
                continue
            delta = (self.reference_performance - m) if self.task_type == "classification" else (m - self.reference_performance)
            if delta > self.degradation_threshold:
                consecutive += 1
                if consecutive >= self.persistence_requirement:
                    onset_step = t - self.persistence_requirement + 1
                    break
            else:
                consecutive = 0

        return deltas, labels, onset_step
