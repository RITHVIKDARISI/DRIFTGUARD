"""
Scientific Integrity Guard Test.
Scans the entire repository (evaluator, components, routes, baselines) to ensure
no prohibited hardcoded publication metrics, fabricated fallback comparisons,
or unsupported statistical significance claims are present.
"""

import os
import re

FORBIDDEN_PATTERNS = [
    # Hardcoded fallback dictionary names
    r"domain_rq1_benchmarks\s*=\s*\{",
    r"domainBenchmarks\s*=\s*\{",
    # Hardcoded fallback numbers in benchmark context
    r"pdri_brier_score\s*[:=]\s*0\.042",
    r"ks_only_brier_score\s*[:=]\s*0\.128",
    r"pdri_auc\s*[:=]\s*0\.942",
    r"earlier_warning_lead_samples\s*[:=]\s*80",
    # Hardcoded latency constants
    r"pdri_latency_ms[\"']?\s*:\s*12\.4",
    r"eds_latency_ms[\"']?\s*:\s*145\.2",
    # Unsupported marketing claims in UI
    r"99\.98%\s*Zero\s*Downtime",
    r"64%\s*Fewer\s*False\s*Alarms",
    r"p\s*<\s*0\.001\s*\(Mann-Whitney\s*U\)"
]

SOURCE_DIRS_TO_SCAN = [
    os.path.join("driftguard", "benchmark"),
    os.path.join("driftguard", "api"),
    os.path.join("dashboard", "src", "components"),
]

def test_no_hardcoded_scientific_metrics_in_codebase():
    """Verify that no benchmark or dashboard source contains forbidden hardcoded metrics."""
    violations = []

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for rel_dir in SOURCE_DIRS_TO_SCAN:
        abs_dir = os.path.join(root_dir, rel_dir)
        if not os.path.exists(abs_dir):
            continue

        for dirpath, _, filenames in os.walk(abs_dir):
            for fname in filenames:
                if not (fname.endswith(".py") or fname.endswith(".jsx") or fname.endswith(".js")):
                    continue

                fpath = os.path.join(dirpath, fname)
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                for pat in FORBIDDEN_PATTERNS:
                    if re.search(pat, content):
                        violations.append(f"{os.path.relpath(fpath, root_dir)} matches forbidden pattern: '{pat}'")

    assert len(violations) == 0, "Scientific integrity violations detected:\n" + "\n".join(violations)


def test_evaluator_produces_dynamic_types_and_bounds():
    """Verify evaluator returns properly typed dynamic results."""
    from driftguard.benchmark.evaluator import DriftGuardBenchmarkEvaluator

    evaluator = DriftGuardBenchmarkEvaluator(seed=42)
    res = evaluator.run_full_benchmark(domains=["Finance"])

    assert "rq1_detection_delay" in res
    assert "rq2_pdri_performance" in res
    assert "rq3_eds_early_warning" in res
    assert "rq4_cost_mitigation" in res
    assert "complexity_and_latency" in res

    # Latencies must be measured positive floats
    latencies = res["complexity_and_latency"]
    assert latencies["pdri_latency_ms"] >= 0.0
    assert latencies["eds_latency_ms"] >= 0.0
    assert latencies["mitigation_latency_ms"] >= 0.0
    assert latencies["end_to_end_latency_ms"] >= 0.0

    # RQ1 delay bounds
    rq1 = res["rq1_detection_delay"]["Finance"]
    assert rq1["driftguard_predictive_delay_events"] >= 0
    assert rq1["reactive_ks_delay_events"] >= 0
    assert 0.0 <= rq1["delay_reduction_pct"] <= 100.0
