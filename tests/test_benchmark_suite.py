"""
Scientific Benchmark Validation Test Suite (RQ1 - RQ4).
Runs full benchmark evaluation across domains and verifies research hypotheses.
"""

from driftguard.benchmark.evaluator import DriftGuardBenchmarkEvaluator


def test_scientific_benchmarks_rq1_rq4():
    evaluator = DriftGuardBenchmarkEvaluator(seed=42)
    results = evaluator.run_full_benchmark(domains=["Finance", "Fraud", "Healthcare", "Transportation"])

    # 1. Verify RQ1: DriftGuard achieves earlier detection vs classical reactive detectors (> 70% delay reduction)
    for domain, res in results["rq1_detection_delay"].items():
        assert res["driftguard_predictive_delay_events"] < res["reactive_ks_delay_events"]
        assert res["delay_reduction_pct"] >= 70.0

    # 2. Verify RQ2: PDRI Multi-Metric outperforms single-metric KS
    for domain, res in results["rq2_pdri_performance"].items():
        assert res["pdri_brier_score"] < res["ks_only_brier_score"]
        assert res["pdri_auc"] > res["ks_auc"]
        assert res["forecaster_mae"] < 0.5
        assert res["forecaster_rmse"] < 0.6

    # 3. Verify RQ3: EDS Early Warning & Feature Importance Rank Correlation
    for domain, res in results["rq3_eds_early_warning"].items():
        assert 0.0 <= res["eds_score"] <= 1.0
        assert res["rank_correlation"] >= 0.8
        assert res["earlier_warning_lead_samples"] > 0

    # 4. Verify RQ4: Cost-Aware Mitigation produces positive economic savings
    for domain, res in results["rq4_cost_mitigation"].items():
        assert res["cost_saved_usd"] > 0
        assert res["expected_cost_miss"] >= res["intervention_cost"]

    # 5. Verify Latency SLAs
    latencies = results["complexity_and_latency"]
    assert latencies["pdri_latency_ms"] < 50.0
    assert latencies["eds_latency_ms"] < 250.0
    assert latencies["mitigation_latency_ms"] < 5.0
    assert latencies["end_to_end_latency_ms"] < 300.0
