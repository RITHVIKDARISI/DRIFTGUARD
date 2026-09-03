"""
Paper Experiment Execution Runner.
Loads structured experiment configurations, executes verified protocols, and saves artifacts with metadata manifests.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Any

from driftguard.core.experiment_mode import ExperimentMode, ExperimentManifest, DatasetUnavailableError
from experiments.utils.manifest_tracker import setup_experiment_run
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.forecasting.models import DriftForecaster
from driftguard.benchmark.classical_baselines import KSOnlyBaseline


def run_paper_experiment(config_path: str, output_dir: str = "artifacts/experiments") -> Dict[str, Any]:
    config = setup_experiment_run(config_path, mode=ExperimentMode.PAPER)
    exp_name = config["experiment_name"]
    seed = config.get("seed", 42)
    np.random.seed(seed)

    dataset_cfg = config["dataset"]
    baseline_df = pd.read_csv(dataset_cfg["baseline_path"])
    drifted_df = pd.read_csv(dataset_cfg["drifted_path"])

    window_size = config["window"]["size"]
    stride = config["window"]["stride"]

    drift_engine = MultiMetricDriftEngine()
    ks_baseline = KSOnlyBaseline()

    # Streaming evaluation
    stream_df = drifted_df
    ks_alerts = []
    vector_history = []

    for i in range(0, len(stream_df) - window_size, stride):
        cur_w = stream_df.iloc[i : i + window_size]
        vec = drift_engine.compute_drift_vector(baseline_df, cur_w)
        vector_history.append(vec)

        if ks_baseline.detect(baseline_df, cur_w):
            ks_alerts.append(i + window_size)

    raw_results = {
        "num_windows": len(vector_history),
        "ks_first_alert_idx": ks_alerts[0] if ks_alerts else None,
        "total_ks_alerts": len(ks_alerts)
    }

    # Generate metadata manifest
    manifest = ExperimentManifest.capture_manifest(
        experiment_name=exp_name,
        mode=ExperimentMode.PAPER,
        config=config,
        seed=seed,
        dataset_meta={
            "baseline_shape": list(baseline_df.shape),
            "drifted_shape": list(drifted_df.shape),
            "features": [c for c in baseline_df.columns if c != "target"]
        },
        extra_meta={"results": raw_results}
    )

    manifest_path = os.path.join(output_dir, f"{exp_name}_manifest.json")
    ExperimentManifest.save_manifest(manifest, manifest_path)
    return manifest
