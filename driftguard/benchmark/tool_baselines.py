"""
Reactive MLOps Tool Baselines (Evidently AI & NannyML Emulation Wrappers).
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class ReactiveToolBaseline:
    """Emulates reactive drift detection behavior of conventional MLOps tools (Evidently AI, NannyML).
    These tools report drift after it occurs; they do NOT forecast future drift probability.
    """

    def __init__(self, tool_name: str = "EvidentlyAI"):
        self.tool_name = tool_name

    def evaluate_drift(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict[str, Any]:
        feature_cols = [c for c in ref_df.columns if c != "target"]
        drifting_count = 0

        for col in feature_cols:
            _, p_val = ks_2samp(ref_df[col].dropna(), cur_df[col].dropna())
            if p_val < 0.05:
                drifting_count += 1

        drift_share = drifting_count / len(feature_cols) if feature_cols else 0.0
        detected = drift_share >= 0.5

        return {
            "tool_name": self.tool_name,
            "drift_detected": detected,
            "drift_share": drift_share,
            "forecast_capability": False, # Reactive only
            "pdri_support": False
        }
