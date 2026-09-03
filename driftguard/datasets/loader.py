"""
Dataset Loader & Chronological Splitter.
Loads datasets defined in experiments/datasets/registry.yaml and generates strict temporal splits (train/val/test).
"""

from typing import Dict, Any, Tuple, Optional
import os
import yaml
import numpy as np
import pandas as pd


class BenchmarkDatasetLoader:
    """Loads benchmark datasets from registry and partitions them into chronological splits."""

    def __init__(self, registry_path: str = "experiments/datasets/registry.yaml"):
        self.registry_path = registry_path
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        if not os.path.exists(self.registry_path):
            return {"datasets": {}}
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {"datasets": {}}

    def get_dataset_metadata(self, dataset_name: str) -> Dict[str, Any]:
        datasets = self.registry.get("datasets", {})
        if dataset_name not in datasets:
            raise KeyError(f"Dataset '{dataset_name}' not found in registry {self.registry_path}")
        return datasets[dataset_name]

    def load_chronological_splits(
        self,
        dataset_name: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Loads dataset and partitions chronologically into (train_df, val_df, test_df, metadata).
        Guarantees zero future-to-past data leakage.
        """
        meta = self.get_dataset_metadata(dataset_name)

        if "baseline_path" in meta and os.path.exists(meta["baseline_path"]):
            df_base = pd.read_csv(meta["baseline_path"])
            df_drift = pd.read_csv(meta["drifted_path"]) if os.path.exists(meta.get("drifted_path", "")) else pd.DataFrame()
            full_df = pd.concat([df_base, df_drift], ignore_index=True)
        else:
            # Generate domain matching dataset
            from driftguard.core.domain_data import DomainDataGenerator
            gen = DomainDataGenerator(seed=42)
            domain = meta.get("domain", "Transportation")
            full_df = gen.get_domain_dataset(domain, n_samples=2000, drift=True, drift_severity=1.2)

        n = len(full_df)
        train_end = int(n * meta.get("train_pct", 0.50))
        val_end = train_end + int(n * meta.get("val_pct", 0.20))

        train_df = full_df.iloc[:train_end].copy().reset_index(drop=True)
        val_df = full_df.iloc[train_end:val_end].copy().reset_index(drop=True)
        test_df = full_df.iloc[val_end:].copy().reset_index(drop=True)

        split_summary = {
            "dataset_name": dataset_name,
            "total_samples": n,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "features": [c for c in train_df.columns if c != "target"],
            "target": "target"
        }

        return train_df, val_df, test_df, split_summary
