"""
Multi-Seed Scientific Orchestrator & Statistical Aggregator.
Runs complete experiment suite (RQ1, RQ2, RQ3, RQ4, Ablations) across multi-seed replications,
computes bootstrap confidence intervals and paired hypothesis tests, and writes artifacts to results/.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from experiments.runners.rq1_detection_runner import run_rq1_experiment
from experiments.runners.rq2_calibration_runner import run_rq2_experiment
from experiments.runners.rq3_eds_runner import run_rq3_experiment
from experiments.runners.rq4_economic_runner import run_rq4_experiment
from experiments.runners.ablation_runner import run_ablation_experiment
from experiments.statistics.hypothesis_testing import StatisticalEvaluator
from driftguard.core.experiment_mode import ExperimentMode, ExperimentManifest


def run_full_scientific_evaluation(
    seeds: List[int] = [42, 43, 44],
    results_dir: str = "results"
) -> Dict[str, Any]:
    os.makedirs(os.path.join(results_dir, "raw"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "aggregated"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "statistics"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "manifests"), exist_ok=True)

    t_start = time.time()
    print(f"Starting Multi-Seed Scientific Evaluation (Seeds: {seeds})...")

    # 1. Run RQ1
    print("  -> Executing RQ1 Detection Delay & FPR Experiment...")
    df_rq1 = run_rq1_experiment(seeds=seeds, output_csv=os.path.join(results_dir, "raw", "rq1_detection_raw.csv"))

    # 2. Run RQ2
    print("  -> Executing RQ2 Calibration & Reliability Experiment...")
    df_rq2 = run_rq2_experiment(seeds=seeds, output_csv=os.path.join(results_dir, "raw", "rq2_calibration_raw.csv"))

    # 3. Run RQ3
    print("  -> Executing RQ3 EDS Early Warning Attribution Experiment...")
    df_rq3 = run_rq3_experiment(seeds=seeds, output_csv=os.path.join(results_dir, "raw", "rq3_eds_raw.csv"))

    # 4. Run RQ4
    print("  -> Executing RQ4 Cost-Aware Economic Policy Experiment...")
    df_rq4 = run_rq4_experiment(seeds=seeds, output_csv=os.path.join(results_dir, "raw", "rq4_economic_raw.csv"))

    # 5. Run Ablations
    print("  -> Executing 10-Way Component Ablation & Horizon Experiment...")
    df_abl = run_ablation_experiment(seeds=seeds, output_csv=os.path.join(results_dir, "raw", "ablation_raw.csv"))

    # Statistical Aggregation
    print("  -> Computing Bootstrap Confidence Intervals & Hypothesis Tests...")

    # RQ1 Stats
    rq1_stats = {}
    for det in df_rq1["detector"].unique():
        delays = df_rq1[df_rq1["detector"] == det]["detection_delay"].values
        rq1_stats[det] = StatisticalEvaluator.compute_bootstrap_ci(delays)

    # RQ2 Stats
    rq2_stats = {}
    for model in df_rq2["model"].unique():
        briers = df_rq2[df_rq2["model"] == model]["brier_score"].values
        aucs = df_rq2[df_rq2["model"] == model]["auc_roc"].values
        rq2_stats[model] = {
            "brier": StatisticalEvaluator.compute_bootstrap_ci(briers),
            "auc": StatisticalEvaluator.compute_bootstrap_ci(aucs)
        }

    # Hypothesis Testing: CalibratedPDRI vs Single_Metric_KS AUC
    pdri_aucs = df_rq2[df_rq2["model"] == "CalibratedPDRI"]["auc_roc"].values
    ks_aucs = df_rq2[df_rq2["model"] == "Single_Metric_KS"]["auc_roc"].values
    psi_aucs = df_rq2[df_rq2["model"] == "Single_Metric_PSI"]["auc_roc"].values

    test_pdri_vs_ks = StatisticalEvaluator.paired_wilcoxon_test(pdri_aucs, ks_aucs)
    test_pdri_vs_ks["comparison"] = "CalibratedPDRI vs Single_Metric_KS (AUC)"

    test_pdri_vs_psi = StatisticalEvaluator.paired_wilcoxon_test(pdri_aucs, psi_aucs)
    test_pdri_vs_psi["comparison"] = "CalibratedPDRI vs Single_Metric_PSI (AUC)"

    # Holm-Bonferroni correction
    corrected_tests = StatisticalEvaluator.holm_bonferroni_correction([test_pdri_vs_ks, test_pdri_vs_psi])

    # Save summary statistics
    summary_stats = {
        "evaluation_timestamp": time.time(),
        "total_elapsed_seconds": round(time.time() - t_start, 2),
        "seeds_evaluated": seeds,
        "rq1_detection_delay_statistics": rq1_stats,
        "rq2_calibration_statistics": rq2_stats,
        "hypothesis_tests": corrected_tests
    }

    stats_path = os.path.join(results_dir, "statistics", "summary_statistics.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    # Save experiment manifest
    manifest = ExperimentManifest.capture_manifest(
        experiment_name="full_scientific_multi_seed_evaluation",
        mode=ExperimentMode.PAPER,
        config={"seeds": seeds, "results_dir": results_dir},
        seed=seeds[0],
        extra_meta={"summary": summary_stats}
    )
    manifest_path = os.path.join(results_dir, "manifests", "full_evaluation_manifest.json")
    ExperimentManifest.save_manifest(manifest, manifest_path)

    print(f"Scientific evaluation completed successfully in {summary_stats['total_elapsed_seconds']}s.")
    return summary_stats
