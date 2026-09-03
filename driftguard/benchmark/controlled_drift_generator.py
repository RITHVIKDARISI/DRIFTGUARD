"""
Scientifically Controlled Synthetic Drift Generator Suite.
Implements 12 controlled drift patterns with rigorous ground-truth metadata annotations:
1. Covariate Drift
2. Concept Drift
3. Label / Prior Shift
4. Abrupt Drift
5. Gradual Drift
6. Incremental Drift
7. Recurring / Periodic Drift
8. Subpopulation / Local Drift
9. Variance-Only Drift
10. Correlation-Structure Drift
11. Noisy / Non-actionable Fluctuation
12. Recovery / Reversion After Drift
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd


class ControlledDriftGenerator:
    """Generates synthetic streams with precise mathematical drift patterns and ground-truth metadata."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def generate_base_data(self, n_samples: int = 2000, n_features: int = 4) -> pd.DataFrame:
        """Generates clean stationary reference data."""
        X = self.rng.normal(0.0, 1.0, size=(n_samples, n_features))
        # Logistic target: y = 1 if sum(X) + noise > 0
        logits = np.sum(X[:, :2], axis=1) - 0.5 * X[:, 2] + self.rng.normal(0, 0.2, n_samples)
        y = (logits > 0.0).astype(int)
        
        cols = [f"f{i+1}" for i in range(n_features)]
        df = pd.DataFrame(X, columns=cols)
        df["target"] = y
        return df

    def generate_stream(
        self,
        drift_type: str,
        n_samples: int = 2000,
        start_index: int = 800,
        end_index: int = 1500,
        severity: float = 1.0,
        affected_features: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generates a streaming dataset with the specified drift pattern and ground-truth metadata.
        """
        df = self.generate_base_data(n_samples=n_samples)
        feature_cols = [c for c in df.columns if c != "target"]
        aff_cols = affected_features or feature_cols[:2]
        aff_indices = [feature_cols.index(c) for c in aff_cols]

        X = df[feature_cols].values.copy()
        y = df["target"].values.copy()
        drift_mask = np.zeros(n_samples, dtype=int)
        changes_target = False

        drift_type = drift_type.lower()

        if drift_type == "covariate":
            # Shifts P(X) by severity * std on affected features
            X[start_index:end_index, aff_indices] += severity * 1.5
            drift_mask[start_index:end_index] = 1

        elif drift_type == "concept":
            # Changes P(Y|X) by inverting decision boundary on affected slice
            changes_target = True
            slice_mask = np.zeros(n_samples, dtype=bool)
            slice_mask[start_index:end_index] = True
            # Invert labels in active drift window for samples with f1 > 0
            cond = slice_mask & (X[:, 0] > -0.2)
            y[cond] = 1 - y[cond]
            drift_mask[start_index:end_index] = 1

        elif drift_type == "label_shift":
            # Changes P(Y) prior distribution
            changes_target = True
            for i in range(start_index, end_index):
                if self.rng.uniform(0, 1) < (0.4 * severity):
                    y[i] = 1
            drift_mask[start_index:end_index] = 1

        elif drift_type == "abrupt":
            # Step shift at start_index
            X[start_index:, aff_indices] += severity * 2.0
            drift_mask[start_index:] = 1

        elif drift_type == "gradual":
            # Linear ramp interpolation
            drift_len = max(1, end_index - start_index)
            weights = np.linspace(0.0, 1.0, drift_len)[:, np.newaxis]
            X[start_index:end_index, aff_indices] += weights * (severity * 2.0)
            X[end_index:, aff_indices] += severity * 2.0
            drift_mask[start_index:] = 1

        elif drift_type == "incremental":
            # Multi-step staircase shift
            step_size = max(1, (end_index - start_index) // 5)
            for step_i, idx in enumerate(range(start_index, end_index, step_size)):
                step_end = min(idx + step_size, n_samples)
                X[idx:step_end, aff_indices] += (step_i + 1) * 0.4 * severity
            X[end_index:, aff_indices] += 2.0 * severity
            drift_mask[start_index:] = 1

        elif drift_type == "recurring":
            # Periodic oscillation
            period = max(20, (end_index - start_index) // 4)
            for i in range(start_index, n_samples):
                phase = np.sin(2 * np.pi * (i - start_index) / period)
                if phase > 0:
                    X[i, aff_indices] += phase * severity * 1.5
                    drift_mask[i] = 1

        elif drift_type == "subpopulation":
            # Drift affects only subpopulation where f3 > 0.5
            sub_mask = np.zeros(n_samples, dtype=bool)
            sub_mask[start_index:end_index] = (X[start_index:end_index, 2] > 0.5)
            X[sub_mask, aff_indices[0]] += severity * 2.5
            drift_mask[sub_mask] = 1

        elif drift_type == "variance_only":
            # Variance expands by (1 + severity) while mean stays 0
            X[start_index:end_index, aff_indices] *= (1.0 + severity * 1.5)
            drift_mask[start_index:end_index] = 1

        elif drift_type == "correlation_structure":
            # Rotates features f1 and f2 to alter covariance without changing mean
            theta = (np.pi / 4.0) * severity
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s], [s, c]])
            X_rot = np.dot(X[start_index:end_index, :2], rot)
            X[start_index:end_index, :2] = X_rot
            drift_mask[start_index:end_index] = 1

        elif drift_type == "noisy_fluctuation":
            # White noise perturbation, non-actionable
            noise = self.rng.normal(0, 0.15 * severity, size=X[start_index:end_index, :].shape)
            X[start_index:end_index, :] += noise
            drift_mask[start_index:end_index] = 0 # Non-actionable drift

        elif drift_type == "recovery":
            # Drift shifts then recovers back to normal
            mid = (start_index + end_index) // 2
            X[start_index:mid, aff_indices] += severity * 2.0
            # From mid to end_index, decay back to 0
            decay = np.linspace(1.0, 0.0, end_index - mid)[:, np.newaxis]
            X[mid:end_index, aff_indices] += decay * (severity * 2.0)
            drift_mask[start_index:end_index] = 1

        else:
            raise ValueError(f"Unknown drift type: {drift_type}")

        out_df = pd.DataFrame(X, columns=feature_cols)
        out_df["target"] = y

        metadata = {
            "drift_type": drift_type,
            "start_index": start_index,
            "end_index": end_index,
            "severity": float(severity),
            "affected_features": aff_cols,
            "changes_target_function": changes_target,
            "total_samples": n_samples,
            "active_drift_sample_count": int(np.sum(drift_mask))
        }

        return out_df, metadata
