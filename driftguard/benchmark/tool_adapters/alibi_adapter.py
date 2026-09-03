"""
Alibi Detect Benchmark Adapter.
Executes genuine Alibi Detect Tabular Drift (e.g. TabularDrift / KSDrift) when installed, otherwise returns clear unavailable status.
"""

from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

try:
    import alibi_detect
    from alibi_detect.cd import KSDrift
    HAS_ALIBI = True
    ALIBI_VERSION = getattr(alibi_detect, "__version__", "unknown")
except ImportError:
    HAS_ALIBI = False
    ALIBI_VERSION = None


class AlibiDetectToolAdapter:
    """Adapter for executing Alibi Detect drift detectors."""

    def __init__(self):
        self.name = "Alibi Detect"
        self.is_available = HAS_ALIBI
        self.version = ALIBI_VERSION

    def evaluate_window(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict[str, Any]:
        if not self.is_available:
            return {
                "tool_name": self.name,
                "status": "Not evaluated in this run (package alibi-detect not installed)",
                "is_available": False,
                "drift_detected": None,
                "version": None
            }

        try:
            features = [c for c in ref_df.columns if c != "target"]
            X_ref = ref_df[features].values
            X_cur = cur_df[features].values

            cd = KSDrift(X_ref, p_val=0.05)
            preds = cd.predict(X_cur)
            data = preds.get("data", {})

            return {
                "tool_name": self.name,
                "status": "SUCCESS",
                "is_available": True,
                "drift_detected": bool(data.get("is_drift", 0) == 1),
                "threshold": float(data.get("threshold", 0.05)),
                "version": self.version
            }
        except Exception as e:
            return {
                "tool_name": self.name,
                "status": f"ERROR during execution: {str(e)}",
                "is_available": True,
                "drift_detected": None,
                "version": self.version
            }

    def metadata(self) -> Dict[str, Any]:
        return {
            "tool_name": self.name,
            "is_installed": self.is_available,
            "version": self.version
        }
