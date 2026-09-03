"""
Manifest Tracking Utilities for Experiments.
"""

from typing import Dict, Any
import os
import json
from driftguard.core.experiment_mode import ExperimentMode, ExperimentManifest, DatasetUnavailableError

def setup_experiment_run(config_path: str, mode: ExperimentMode = ExperimentMode.PAPER) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # In PAPER mode, enforce dataset existence
    if mode == ExperimentMode.PAPER:
        dataset_cfg = config.get("dataset", {})
        baseline_path = dataset_cfg.get("baseline_path")
        drifted_path = dataset_cfg.get("drifted_path")

        if baseline_path and not os.path.exists(baseline_path):
            raise DatasetUnavailableError(f"PAPER mode error: Required baseline dataset not found at {baseline_path}")
        if drifted_path and not os.path.exists(drifted_path):
            raise DatasetUnavailableError(f"PAPER mode error: Required drifted dataset not found at {drifted_path}")

    return config
