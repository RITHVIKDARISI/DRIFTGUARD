"""
NannyML Benchmark Adapter.
Executes genuine NannyML drift calculation when installed, otherwise returns clear unavailable status.
"""

from typing import Dict, Any, Optional
import pandas as pd

try:
    import nannyml as nml
    HAS_NANNYML = True
    NANNYML_VERSION = getattr(nml, "__version__", "unknown")
except ImportError:
    HAS_NANNYML = False
    NANNYML_VERSION = None


class NannyMLToolAdapter:
    """Adapter for executing NannyML Univariate/Multivariate Drift."""

    def __init__(self):
        self.name = "NannyML"
        self.is_available = HAS_NANNYML
        self.version = NANNYML_VERSION

    def evaluate_window(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Dict[str, Any]:
        if not self.is_available:
            return {
                "tool_name": self.name,
                "status": "Not evaluated in this run (package nannyml not installed)",
                "is_available": False,
                "drift_detected": None,
                "version": None
            }

        try:
            features = [c for c in ref_df.columns if c != "target"]
            calc = nml.UnivariateDriftCalculator(column_names=features)
            calc.fit(ref_df)
            res = calc.calculate(cur_df)
            res_df = res.to_df()
            
            alerts = res_df.filter(regex=r"alert$").values
            drift_detected = bool(alerts.any()) if len(alerts) > 0 else False

            return {
                "tool_name": self.name,
                "status": "SUCCESS",
                "is_available": True,
                "drift_detected": drift_detected,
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
