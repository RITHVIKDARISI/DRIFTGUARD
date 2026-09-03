"""
High-Precision Empirical Runtime and Memory Profiling Suite.
Measures computational complexity using time.perf_counter_ns() with warmup iterations and empirical percentiles (p50, p95, p99).
"""

from typing import Dict, Any, Callable, List
import time
import platform
import psutil
import os
import numpy as np
import pandas as pd


class RuntimeProfiler:
    """Profiles execution latency and memory consumption of MLOps pipeline components."""

    @staticmethod
    def get_hardware_environment() -> Dict[str, Any]:
        """Captures hardware and OS runtime environment metadata."""
        return {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count_logical": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2)
        }

    @staticmethod
    def profile_callable(
        fn: Callable,
        warmup_runs: int = 5,
        benchmark_runs: int = 100,
        *args,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Executes warmup runs followed by benchmark_runs measurements.
        Computes latency metrics in milliseconds.
        """
        # Warmup
        for _ in range(warmup_runs):
            fn(*args, **kwargs)

        latencies_ms = []
        process = psutil.Process(os.getpid())
        mem_before_mb = process.memory_info().rss / (1024 * 1024)

        for _ in range(benchmark_runs):
            t0 = time.perf_counter_ns()
            fn(*args, **kwargs)
            t1 = time.perf_counter_ns()
            latencies_ms.append((t1 - t0) / 1_000_000.0)

        mem_after_mb = process.memory_info().rss / (1024 * 1024)
        lat_arr = np.array(latencies_ms)

        return {
            "warmup_runs": warmup_runs,
            "benchmark_runs": benchmark_runs,
            "mean_ms": float(np.round(np.mean(lat_arr), 3)),
            "median_ms": float(np.round(np.median(lat_arr), 3)),
            "p95_ms": float(np.round(np.percentile(lat_arr, 95), 3)),
            "p99_ms": float(np.round(np.percentile(lat_arr, 99), 3)),
            "std_ms": float(np.round(np.std(lat_arr), 3)),
            "min_ms": float(np.round(np.min(lat_arr), 3)),
            "max_ms": float(np.round(np.max(lat_arr), 3)),
            "memory_delta_mb": float(np.round(mem_after_mb - mem_before_mb, 3))
        }

    @classmethod
    def benchmark_system_components(cls) -> Dict[str, Any]:
        """Runs empirical latency benchmarking across all DriftGuard modules."""
        from driftguard.drift.engine import MultiMetricDriftEngine
        from driftguard.pdri.calibrated_pdri import CalibratedPDRI
        from driftguard.mitigation.economic_model import DecisionTheoreticCostModel
        from driftguard.core.domain_data import DomainDataGenerator

        gen = DomainDataGenerator(seed=42)
        ref_df = gen.get_domain_dataset("Transportation", n_samples=300, drift=False)
        cur_df = gen.get_domain_dataset("Transportation", n_samples=300, drift=True)

        engine = MultiMetricDriftEngine()
        calib_pdri = CalibratedPDRI(base_estimator="logistic")
        X_dummy = np.random.uniform(0, 1, size=(20, 12))
        y_dummy = np.random.choice([0, 1], size=20)
        calib_pdri.fit_and_calibrate(X_dummy, y_dummy)

        # 1. Drift Engine
        drift_prof = cls.profile_callable(engine.compute_drift_vector, 3, 30, ref_df, cur_df)

        # 2. PDRI Estimation
        pdri_prof = cls.profile_callable(calib_pdri.estimate_risk_probability, 5, 50, X_dummy[0])

        # 3. Decision-Theoretic Mitigation
        mitigation_prof = cls.profile_callable(
            DecisionTheoreticCostModel.evaluate_optimal_action, 5, 50, "Transportation", 0.75
        )

        return {
            "hardware_metadata": cls.get_hardware_environment(),
            "drift_engine_latency": drift_prof,
            "pdri_latency": pdri_prof,
            "mitigation_latency": mitigation_prof
        }
