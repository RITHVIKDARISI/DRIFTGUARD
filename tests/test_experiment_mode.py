"""
Unit Tests for Experiment Modes (DEMO vs PAPER) and Manifest Provenance.
"""

import os
import json
from driftguard.core.experiment_mode import ExperimentMode, ExperimentManifest, DatasetUnavailableError
from experiments.utils.manifest_tracker import setup_experiment_run


def test_experiment_manifest_generation():
    manifest = ExperimentManifest.capture_manifest(
        experiment_name="test_exp",
        mode=ExperimentMode.PAPER,
        config={"param1": 10},
        seed=123
    )
    assert manifest["experiment_name"] == "test_exp"
    assert manifest["mode"] == "PAPER"
    assert manifest["random_seed"] == 123
    assert "installed_package_versions" in manifest
    assert "system_environment" in manifest


def test_paper_mode_enforces_dataset_existence():
    # Test with non-existent dataset
    dummy_config = {
        "experiment_name": "dummy_missing",
        "dataset": {
            "baseline_path": "data/non_existent_file_xyz.csv"
        }
    }
    dummy_path = "tests/temp_missing_config.json"
    with open(dummy_path, "w", encoding="utf-8") as f:
        json.dump(dummy_config, f)

    try:
        error_raised = False
        try:
            setup_experiment_run(dummy_path, mode=ExperimentMode.PAPER)
        except DatasetUnavailableError:
            error_raised = True
        assert error_raised, "Expected DatasetUnavailableError when required real dataset is missing in PAPER mode"
    finally:
        if os.path.exists(dummy_path):
            os.remove(dummy_path)
