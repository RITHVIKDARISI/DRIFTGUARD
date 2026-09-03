"""
Unit Tests for Benchmark Dataset Registry and Chronological Splits.
"""

from driftguard.datasets.loader import BenchmarkDatasetLoader


def test_registry_metadata_and_temporal_splits():
    loader = BenchmarkDatasetLoader(registry_path="experiments/datasets/registry.yaml")
    meta = loader.get_dataset_metadata("transportation_nyc_taxi")
    assert meta["domain"] == "Transportation"
    assert "features" in meta

    train_df, val_df, test_df, split_summary = loader.load_chronological_splits("transportation_nyc_taxi")
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    assert split_summary["total_samples"] == len(train_df) + len(val_df) + len(test_df)
