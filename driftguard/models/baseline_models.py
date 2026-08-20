"""
Baseline Domain Machine Learning Models and Uncertainty Estimator.
Supports XGBoost and Scikit-Learn Random Forest classifiers.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb


class DomainBaselineModel:
    """Wraps baseline machine learning models for a specific domain with uncertainty estimation."""

    def __init__(self, domain: str, model_type: str = "xgboost"):
        self.domain = domain
        self.model_type = model_type
        self.model = None
        self.feature_names = []

    def fit(self, df: pd.DataFrame, target_col: str = "target"):
        X = df.drop(columns=[target_col])
        y = df[target_col]
        self.feature_names = list(X.columns)

        if self.model_type == "xgboost":
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                eval_metric="logloss"
            )
            self.model.fit(X, y)
        else:
            self.model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
            self.model.fit(X, y)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names] if set(self.feature_names).issubset(df.columns) else df.drop(columns=["target"], errors="ignore")
        return self.model.predict_proba(X)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names] if set(self.feature_names).issubset(df.columns) else df.drop(columns=["target"], errors="ignore")
        return self.model.predict(X)

    def estimate_uncertainty(self, df: pd.DataFrame, n_iterations: int = 10, seed: int = 42) -> float:
        """Estimates model predictive uncertainty via feature perturb / ensemble variance."""
        X = df[self.feature_names] if set(self.feature_names).issubset(df.columns) else df.drop(columns=["target"], errors="ignore")
        
        # Calculate feature-wise standard deviations to scale noise appropriately
        feature_stds = np.std(X.values, axis=0) + 1e-8
        
        # Seeded RandomState to ensure reproducibility of uncertainty values
        rng = np.random.RandomState(seed)
        
        variances = []
        for _ in range(n_iterations):
            # Scale-aware noise: perturbation is proportional to each feature's natural range/spread
            noise = rng.normal(0, 0.05, size=X.shape) * feature_stds
            X_noisy = pd.DataFrame(X.values + noise, columns=X.columns)
            p = self.model.predict_proba(X_noisy)[:, 1]
            variances.append(p)
            
        variance = np.var(np.array(variances), axis=0)
        return float(np.mean(variance))

    def evaluate(self, df: pd.DataFrame, target_col: str = "target") -> Dict[str, float]:
        X = df[self.feature_names]
        y_true = df[target_col]
        y_pred = self.predict(df)
        y_proba = self.predict_proba(df)[:, 1]

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else 0.5
        }
