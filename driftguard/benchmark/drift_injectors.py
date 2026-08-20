"""
Synthetic Drift Injector Suite.
Injects controlled Covariate, Concept, Label, Abrupt, Gradual, and Seasonal drift into datasets.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


class SyntheticDriftInjector:
    """Injects precise synthetic drift patterns for stress testing and benchmark comparisons."""

    @staticmethod
    def inject_covariate_drift(df: pd.DataFrame, severity: float = 1.0, feature_ratio: float = 0.5) -> pd.DataFrame:
        """Shifts feature distribution P(X) without changing P(Y|X)."""
        df_out = df.copy()
        feature_cols = [c for c in df_out.columns if c != "target"]
        n_shift = max(1, int(len(feature_cols) * feature_ratio))
        cols_to_shift = feature_cols[:n_shift]

        for col in cols_to_shift:
            std = np.std(df_out[col]) + 1e-5
            df_out[col] += severity * 1.5 * std
        return df_out

    @staticmethod
    def inject_concept_drift(df: pd.DataFrame, severity: float = 1.0) -> pd.DataFrame:
        """Shifts target mapping P(Y|X) while leaving P(X) unchanged (flips labels for specific sub-regions)."""
        df_out = df.copy()
        if "target" not in df_out.columns:
            return df_out
        
        # Flip targets in high-density region
        n_flip = int(len(df_out) * 0.3 * severity)
        idx_to_flip = np.random.choice(len(df_out), n_flip, replace=False)
        df_out.loc[idx_to_flip, "target"] = 1 - df_out.loc[idx_to_flip, "target"]
        return df_out

    @staticmethod
    def inject_abrupt_drift(df: pd.DataFrame, onset_pct: float = 0.5, severity: float = 1.2) -> pd.DataFrame:
        """Sudden step change in distribution starting at onset_pct."""
        df_out = df.copy()
        onset_idx = int(len(df_out) * onset_pct)
        feature_cols = [c for c in df_out.columns if c != "target"]

        for col in feature_cols:
            std = np.std(df_out[col]) + 1e-5
            df_out.iloc[onset_idx:, df_out.columns.get_loc(col)] += severity * 2.0 * std
        return df_out

    @staticmethod
    def inject_gradual_drift(df: pd.DataFrame, start_pct: float = 0.3, severity: float = 1.2) -> pd.DataFrame:
        """Ramps drift severity linearly from start_pct to end of dataframe."""
        df_out = df.copy()
        n_samples = len(df_out)
        start_idx = int(n_samples * start_pct)
        feature_cols = [c for c in df_out.columns if c != "target"]

        ramp = np.linspace(0, severity * 2.0, n_samples - start_idx)

        for col in feature_cols:
            std = np.std(df_out[col]) + 1e-5
            df_out.iloc[start_idx:, df_out.columns.get_loc(col)] += ramp * std
        return df_out
