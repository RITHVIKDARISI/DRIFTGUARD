"""
Scientific Benchmark Validation Test Suite (RQ1 - RQ4).
Validates benchmark schema correctness, numerical bounds, and reproducible evaluation execution.
"""

from math import isclose

from driftguard.benchmark.evaluator import DriftGuardBenchmarkEvaluator


def test_scientific_benchmarks_rq1_rq4():
    evaluator = DriftGuardBenchmarkEvaluator(seed=42)
    results = evaluator.run_full_benchmark(domains=["Finance", "Fraud", "Healthcare", "Transportation"])

    # 1. Verify RQ1 schema & bounds
    assert "rq1_detection_delay" in results
    for domain, res in results["rq1_detection_delay"].items():
        assert "driftguard_predictive_delay_events" in res
        assert "reactive_ks_delay_events" in res
        assert "delay_reduction_pct" in res
        predictive_delay = res["driftguard_predictive_delay_events"]
        reactive_delay = res["reactive_ks_delay_events"]
        assert predictive_delay >= 0
        assert reactive_delay >= 0

        # Negative reductions correctly indicate slower detection than reactive KS.
        reduction = res["delay_reduction_pct"]
        if reactive_delay == 0:
            # The evaluator reports zero when the relative change is undefined.
            assert reduction == 0.0, (domain, res)
        else:
            expected = 100 * (reactive_delay - predictive_delay) / reactive_delay
            # The evaluator reports percentages rounded to two decimal places.
            assert reduction == round(reduction, 2), (domain, res)
            assert isclose(reduction, expected, rel_tol=0.0, abs_tol=0.005 + 1e-12), (
                domain, reduction, expected
            )

    # 2. Verify RQ2 schema & bounds
    assert "rq2_pdri_performance" in results
    for domain, res in results["rq2_pdri_performance"].items():
        assert 0.0 <= res["pdri_brier_score"] <= 1.0
        assert 0.0 <= res["ks_only_brier_score"] <= 1.0
        assert 0.0 <= res["pdri_auc"] <= 1.0
        assert 0.0 <= res["ks_auc"] <= 1.0
        assert res["forecaster_mae"] >= 0.0
        assert res["forecaster_rmse"] >= 0.0

    # 3. Verify RQ3 schema & bounds
    assert "rq3_eds_early_warning" in results
    for domain, res in results["rq3_eds_early_warning"].items():
        assert 0.0 <= res["eds_score"] <= 1.0
        assert -1.0 <= res["rank_correlation"] <= 1.0
        assert res["earlier_warning_lead_samples"] >= 0

    # 4. Verify RQ4 schema & bounds
    assert "rq4_cost_mitigation" in results
    for domain, res in results["rq4_cost_mitigation"].items():
        assert res["recommended_action"] in [
            "CONTINUE_MONITORING", "INCREASE_FREQUENCY", "SHADOW_DEPLOYMENT", "RETRAIN_MODEL", "ROLLBACK"
        ]
        assert res["expected_cost_miss"] >= 0.0
        assert res["intervention_cost"] >= 0.0

    # 5. Verify Latency SLAs
    latencies = results["complexity_and_latency"]
    assert latencies["pdri_latency_ms"] >= 0.0
    assert latencies["eds_latency_ms"] >= 0.0
    assert latencies["mitigation_latency_ms"] >= 0.0
    assert latencies["end_to_end_latency_ms"] >= 0.0
