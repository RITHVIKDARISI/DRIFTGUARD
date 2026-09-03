"""
Evidently AI Benchmark Adapter.
Executes genuine Evidently data drift reports when installed, otherwise returns clear unavailable status.
"""

from typing import Dict, Any, Optional
import pandas as pd

try:
    import evidently
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    HAS_EVIDENTLY = True
    EVIDENTLY_VERSION = getattr(evidently, "__version__", "unknown")
except ImportError:
    HAS_EVIDENTLY = False
    EVIDENTLY_VERSION = None


class EvidentlyToolAdapter:
    """Adapter for executing Evidently AI Data Drift Preset."""

    def __init__(self):
        self.name = "Evidently AI"
        self.is_available = HAS_EVIDENTLY
        self.version = EVIDENTLY_VERSION

    def evaluate_window(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict[str, Any]:
        if not self.is_available:
            return {
                "tool_name": self.name,
                "status": "Not evaluated in this run (package evidently not installed)",
                "is_available": False,
                "drift_detected": None,
                "share_of_drifted_columns": None,
                "version": None
            }

        try:
            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_df, current_data=cur_df)
            res_dict = report.as_dict()

            metrics = res_dict.get("metrics", [{}])[0].get("result", {})
            return {
                "tool_name": self.name,
                "status": "SUCCESS",
                "is_available": True,
                "drift_detected": bool(metrics.get("dataset_drift", False)),
                "share_of_drifted_columns": float(metrics.get("share_of_drifted_columns", 0.0)),
                "number_of_drifted_columns": int(metrics.get("number_of_drifted_columns", 0)),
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
