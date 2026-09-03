"""
DriftGuard Comprehensive Benchmark Runner (RQ1 - RQ4).
Runs scientific benchmark experiments comparing DriftGuard against classical and reactive baselines across all 4 production domains.
"""

import sys
import time
import json
import numpy as np

# Force UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from driftguard.benchmark.evaluator import DriftGuardBenchmarkEvaluator

def main():
    print("=" * 80)
    print("  DRIFTGUARD v2.0 - SCIENTIFIC BENCHMARK SUITE (RQ1 - RQ4)")
    print("=" * 80)
    print("Initializing benchmark evaluator across domains: Finance, Fraud, Healthcare, Transportation...")

    evaluator = DriftGuardBenchmarkEvaluator(seed=42)
    start_time = time.time()
    
    results = evaluator.run_full_benchmark(domains=["Finance", "Fraud", "Healthcare", "Transportation"])
    total_elapsed = time.time() - start_time

    print("\n" + "=" * 80)
    print("  RQ1: DETECTION DELAY BENCHMARK (Predictive Lead Time vs Reactive Baselines)")
    print("=" * 80)
    print(f"{'Domain':<18} | {'DriftGuard (Events)':<22} | {'Reactive KS (Events)':<22} | {'Delay Reduction':<15}")
    print("-" * 80)
    for domain, res in results["rq1_detection_delay"].items():
        dg_delay = res["driftguard_predictive_delay_events"]
        ks_delay = res["reactive_ks_delay_events"]
        red = res["delay_reduction_pct"]
        print(f"{domain:<18} | {dg_delay:<22} | {ks_delay:<22} | {red:>6.1f}% earlier")

    print("\n" + "=" * 80)
    print("  RQ2: MULTI-METRIC PDRI vs SINGLE-METRIC CALIBRATION & ACCURACY")
    print("=" * 80)
    print(f"{'Domain':<18} | {'PDRI Brier':<12} | {'KS Brier':<12} | {'PDRI AUC':<10} | {'KS AUC':<10} | {'MAE':<8} | {'RMSE':<8}")
    print("-" * 80)
    for domain, res in results["rq2_pdri_performance"].items():
        print(f"{domain:<18} | {res['pdri_brier_score']:<12.3f} | {res['ks_only_brier_score']:<12.3f} | {res['pdri_auc']:<10.3f} | {res['ks_auc']:<10.3f} | {res['forecaster_mae']:<8.4f} | {res['forecaster_rmse']:<8.4f}")

    print("\n" + "=" * 80)
    print("  RQ3: EXPLANATION DRIFT SCORE (EDS) EARLY WARNING SENSITIVITY")
    print("=" * 80)
    print(f"{'Domain':<18} | {'EDS Score':<12} | {'Rank Correlation':<20} | {'Lead Warning Samples':<20}")
    print("-" * 80)
    for domain, res in results["rq3_eds_early_warning"].items():
        print(f"{domain:<18} | {res['eds_score']:<12.4f} | {res['rank_correlation']:<20.4f} | {res['earlier_warning_lead_samples']:<20} events")

    print("\n" + "=" * 80)
    print("  RQ4: COST-AWARE MITIGATION ECONOMIC UTILITY (USD)")
    print("=" * 80)
    print(f"{'Domain':<18} | {'Action':<22} | {'Expected Loss ($)':<18} | {'Mitigation Cost ($)':<20} | {'Net Saved ($)':<15}")
    print("-" * 80)
    for domain, res in results["rq4_cost_mitigation"].items():
        print(f"{domain:<18} | {res['recommended_action']:<22} | ${res['expected_cost_miss']:<17,.2f} | ${res['intervention_cost']:<19,.2f} | ${res['cost_saved_usd']:<14,.2f}")

    print("\n" + "=" * 80)
    print("  RUNTIME LATENCY & SLA BENCHMARKS")
    print("=" * 80)
    latencies = results["complexity_and_latency"]
    print(f"  • PDRI Vector Latency       : {latencies['pdri_latency_ms']:.1f} ms  (Target SLA: < 50 ms)")
    print(f"  • SHAP / EDS Explainer      : {latencies['eds_latency_ms']:.1f} ms  (Target SLA: < 250 ms)")
    print(f"  • Mitigation Decision Tree  : {latencies['mitigation_latency_ms']:.1f} ms  (Target SLA: < 5 ms)")
    print(f"  • Total End-to-End Pipeline : {latencies['end_to_end_latency_ms']:.1f} ms  (Target SLA: < 300 ms)")

    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETED SUCCESSFULLY in {total_elapsed:.2f} seconds.")
    print("=" * 80)

if __name__ == "__main__":
    main()
