"""
Drift Forecast Dataset Construction Module.
Transforms historical sliding windows into time-series sequences of drift metrics for model training.
"""

from typing import List, Tuple, Dict, Any
import numpy as np
import pandas as pd

from driftguard.drift.engine import MultiMetricDriftEngine


class DriftForecastDatasetBuilder:
    """Constructs dataset X_t -> Y_{t+H} for predictive drift forecasting models."""

    def __init__(self, window_size: int = 300, stride: int = 50, horizon: int = 1):
        self.window_size = window_size
        self.stride = stride
        self.horizon = horizon
        self.drift_engine = MultiMetricDriftEngine()

    def build_forecast_dataset(self, reference_df: pd.DataFrame, stream_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Generates drift metric sequence X and targets Y from a raw streaming DataFrame."""
        drift_vectors = []
        n_samples = len(stream_df)

        for i in range(0, n_samples - self.window_size + 1, self.stride):
            cur_window = stream_df.iloc[i : i + self.window_size]
            vec = self.drift_engine.compute_drift_vector(reference_df, cur_window)
            drift_vectors.append(vec)

        if len(drift_vectors) <= self.horizon:
            # Fallback if stream is too short
            X_arr = np.zeros((1, 4))
            Y_arr = np.zeros((1, 1))
            return X_arr, Y_arr, drift_vectors

        # Feature matrix: [mean_ks, mean_psi, mmd, wasserstein]
        feature_matrix = np.array([
            [v["mean_ks"], v["mean_psi"], v["mmd"], v["wasserstein"]]
            for v in drift_vectors
        ])

        X, Y = [], []
        seq_len = 5
        
        if len(feature_matrix) < seq_len + self.horizon:
            # Fallback if stream is too short to form a single sequence
            X_arr = np.zeros((1, seq_len, 4))
            Y_arr = np.zeros((1, 1))
            return X_arr, Y_arr, drift_vectors

        for t in range(seq_len - 1, len(feature_matrix) - self.horizon):
            X.append(feature_matrix[t - seq_len + 1 : t + 1])
            # Target is the max drift intensity in horizon H
            future_drift = np.max(feature_matrix[t + 1 : t + 1 + self.horizon, 0]) # max_ks in future
            Y.append(future_drift)

        return np.array(X), np.array(Y), drift_vectors
