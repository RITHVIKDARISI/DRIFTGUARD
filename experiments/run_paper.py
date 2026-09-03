"""
One-Command Reproducible Paper Pipeline Runner.
Executes end-to-end research experimental protocol:
1. Dataset validation
2. Experiment manifest creation
3. RQ1-RQ4 + Ablation execution
4. Multi-seed bootstrap & hypothesis statistical testing
5. Automated figure generation
6. Automated table generation
"""

import os
import sys
import argparse
import time

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import yaml
import json

from experiments.runners.rq1_detection_runner import run_rq1_experiment
from experiments.runners.rq2_calibration_runner import run_rq2_experiment
from experiments.runners.rq3_eds_runner import run_rq3_experiment
from experiments.runners.rq4_economic_runner import run_rq4_experiment
from experiments.runners.ablation_runner import run_ablation_experiment
from experiments.runners.multi_seed_runner import run_full_scientific_evaluation
from scripts.generate_paper_figures import generate_all_paper_figures
from scripts.generate_paper_tables import generate_all_paper_tables
from driftguard.core.experiment_mode import ExperimentMode, ExperimentManifest


def main():
    parser = argparse.ArgumentParser(description="DriftGuard One-Command Reproducible Paper Runner")
    parser.add_argument("--config", type=str, default="experiments/configs/paper.yaml", help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test mode with single seed")
    parser.add_argument("--resume", action="store_true", help="Resume and reuse existing raw artifacts")
    parser.add_argument("--rq", type=str, choices=["RQ1", "RQ2", "RQ3", "RQ4", "ALL"], default="ALL", help="Target RQ to execute")
    args = parser.parse_args()

    # Load config
    cfg_path = args.config
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    results_dir = cfg.get("results_dir", "results")
    figures_dir = cfg.get("figures_dir", "figures/generated")
    tables_dir = cfg.get("tables_dir", "tables/generated")
    seeds = cfg.get("smoke_seeds", [42]) if args.smoke else cfg.get("seeds", [42, 43, 44])

    print("=" * 70)
    print(" DRIFTGUARD RESEARCH-GRADE REPRODUCIBLE EXPERIMENT PIPELINE")
    print(f" Mode: {'SMOKE TEST' if args.smoke else 'FULL PAPER REPLICATION'}")
    print(f" Target: {args.rq} | Seeds: {seeds} | Results Dir: {results_dir}")
    print("=" * 70)

    t0 = time.time()

    if args.rq in ["ALL", "RQ1", "RQ2", "RQ3", "RQ4"]:
        summary_stats = run_full_scientific_evaluation(seeds=seeds, results_dir=results_dir)

    print("\n[Step 2/3] Generating publication-grade figures...")
    generate_all_paper_figures(results_dir=results_dir, output_dir=figures_dir)

    print("\n[Step 3/3] Generating publication-grade tables (CSV, LaTeX, Markdown)...")
    generate_all_paper_tables(results_dir=results_dir, output_dir=tables_dir)

    total_time = round(time.time() - t0, 2)
    print("\n" + "=" * 70)
    print(f" PIPELINE COMPLETE IN {total_time}s")
    print(f" Figures saved to: {figures_dir}")
    print(f" Tables saved to:  {tables_dir}")
    print(f" Manifest saved:   {results_dir}/manifests/full_evaluation_manifest.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
