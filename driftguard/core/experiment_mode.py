"""
Experiment Execution Mode and Metadata Manifest Infrastructure.
Strictly separates DEMO mode (synthetic fallbacks permitted) from PAPER mode (real datasets required, strict provenance tracking).
"""

from enum import Enum
from typing import Dict, Any, Optional
import os
import sys
import json
import time
import platform
import subprocess
from datetime import datetime, timezone


class ExperimentMode(str, Enum):
    DEMO = "DEMO"
    PAPER = "PAPER"


class DatasetUnavailableError(Exception):
    """Raised in PAPER mode when a required real dataset is missing or unverified."""
    pass


class ExperimentManifest:
    """Generates and persists machine-readable experiment provenance manifests."""

    @staticmethod
    def capture_manifest(
        experiment_name: str,
        mode: ExperimentMode,
        config: Dict[str, Any],
        seed: int,
        dataset_meta: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        git_sha = "unknown"
        try:
            git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
        except Exception:
            pass

        installed_packages = {}
        for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "torch", "shap"]:
            try:
                mod = __import__(pkg.replace("-", "_"))
                installed_packages[pkg] = getattr(mod, "__version__", "unknown")
            except Exception:
                installed_packages[pkg] = "not_installed"

        manifest = {
            "manifest_schema_version": "1.0.0",
            "experiment_name": experiment_name,
            "mode": mode.value if isinstance(mode, ExperimentMode) else str(mode),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": seed,
            "git_commit_sha": git_sha,
            "system_environment": {
                "python_version": sys.version,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "os": platform.system()
            },
            "installed_package_versions": installed_packages,
            "config": config,
            "dataset_metadata": dataset_meta or {},
            "extra_metadata": extra_meta or {}
        }
        return manifest

    @staticmethod
    def save_manifest(manifest: Dict[str, Any], output_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return output_path
