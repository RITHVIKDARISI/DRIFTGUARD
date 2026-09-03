"""
Automated Research Paper Figure Generation Script.
Generates publication-quality charts (PNG/PDF) based strictly on empirical artifacts in results/.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_all_paper_figures(
    results_dir: str = "results",
    output_dir: str = "figures/generated"
):
    os.makedirs(output_dir, exist_ok=True)
    raw_dir = os.path.join(results_dir, "raw")
    stats_file = os.path.join(results_dir, "statistics", "summary_statistics.json")

    # Set publication plot style
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 14,
        "figure.autolayout": True
    })

    # 1. Fig 1: RQ1 Detection Delay vs False Positives
    rq1_csv = os.path.join(raw_dir, "rq1_detection_raw.csv")
    if os.path.exists(rq1_csv):
        df_rq1 = pd.read_csv(rq1_csv)
        plt.figure(figsize=(7, 4.5))
        for det in df_rq1["detector"].unique():
            sub = df_rq1[df_rq1["detector"] == det]
            plt.scatter(sub["false_positives"], sub["detection_delay"], label=det, s=45, alpha=0.8)
        plt.xlabel("False Positives (Events)")
        plt.ylabel("Detection Delay (Samples)")
        plt.title("RQ1: Detection Delay vs. False Positive Events")
        plt.legend(frameon=True)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig1_rq1_delay_vs_fpr.png"), dpi=300)
        plt.close()

    # 2. Fig 2: RQ2 AUC-ROC Comparison
    rq2_csv = os.path.join(raw_dir, "rq2_calibration_raw.csv")
    if os.path.exists(rq2_csv):
        df_rq2 = pd.read_csv(rq2_csv)
        plt.figure(figsize=(7, 4.5))
        models = df_rq2["model"].unique()
        auc_means = [df_rq2[df_rq2["model"] == m]["auc_roc"].mean() for m in models]
        auc_stds = [df_rq2[df_rq2["model"] == m]["auc_roc"].std() for m in models]

        bars = plt.bar(models, auc_means, yerr=auc_stds, capsize=5, color="#1f77b4", alpha=0.85)
        plt.ylabel("Area Under ROC Curve (AUROC)")
        plt.title("RQ2: Degradation Risk AUROC Comparison")
        plt.xticks(rotation=20, ha="right")
        plt.ylim(0, 1.05)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig2_rq2_roc_curves.png"), dpi=300)
        plt.close()

    # 3. Fig 3: RQ2 Brier Score and ECE
    if os.path.exists(rq2_csv):
        df_rq2 = pd.read_csv(rq2_csv)
        plt.figure(figsize=(7, 4.5))
        models = df_rq2["model"].unique()
        brier_means = [df_rq2[df_rq2["model"] == m]["brier_score"].mean() for m in models]
        ece_means = [df_rq2[df_rq2["model"] == m]["ece"].mean() for m in models]

        x = np.arange(len(models))
        width = 0.35
        plt.bar(x - width/2, brier_means, width, label="Brier Score (Lower is better)", color="#ff7f0e", alpha=0.85)
        plt.bar(x + width/2, ece_means, width, label="ECE (Lower is better)", color="#2ca02c", alpha=0.85)
        plt.xticks(x, models, rotation=20, ha="right")
        plt.ylabel("Error Score")
        plt.title("RQ2: Probability Calibration Quality (Brier Score & ECE)")
        plt.legend(frameon=True)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig3_rq2_brier_ece_comparison.png"), dpi=300)
        plt.close()

    # 4. Fig 4: RQ3 EDS Lead Time Distribution
    rq3_csv = os.path.join(raw_dir, "rq3_eds_raw.csv")
    if os.path.exists(rq3_csv):
        df_rq3 = pd.read_csv(rq3_csv)
        plt.figure(figsize=(7, 4.5))
        scenarios = df_rq3["scenario"].unique()
        lead_times = [df_rq3[df_rq3["scenario"] == s]["eds_lead_time_samples"].values for s in scenarios]
        plt.boxplot(lead_times, labels=[s.replace("Scenario_", "") for s in scenarios])
        plt.ylabel("Early Warning Lead Time (Samples)")
        plt.title("RQ3: Explanation Drift Score (EDS) Early Warning Lead Time")
        plt.xticks(rotation=15, ha="right")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig4_rq3_eds_lead_time.png"), dpi=300)
        plt.close()

    # 5. Fig 5: RQ4 Economic Cumulative Cost Comparison
    rq4_csv = os.path.join(raw_dir, "rq4_economic_raw.csv")
    if os.path.exists(rq4_csv):
        df_rq4 = pd.read_csv(rq4_csv)
        plt.figure(figsize=(7.5, 4.5))
        policies = df_rq4["policy"].unique()
        cost_means = [df_rq4[df_rq4["policy"] == p]["total_cost_usd"].mean() for p in policies]
        regret_means = [df_rq4[df_rq4["policy"] == p]["cumulative_regret_usd"].mean() for p in policies]

        x = np.arange(len(policies))
        width = 0.35
        plt.bar(x - width/2, cost_means, width, label="Total Cost ($)", color="#d62728", alpha=0.85)
        plt.bar(x + width/2, regret_means, width, label="Regret vs Oracle ($)", color="#9467bd", alpha=0.85)
        plt.xticks(x, [p.replace("_", " ") for p in policies], rotation=20, ha="right")
        plt.ylabel("USD ($)")
        plt.title("RQ4: MLOps Economic Policy Cost & Regret")
        plt.legend(frameon=True)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig5_rq4_cost_regret_comparison.png"), dpi=300)
        plt.close()

    # 6. Fig 6: Ablation Study
    abl_csv = os.path.join(raw_dir, "ablation_raw.csv")
    if os.path.exists(abl_csv):
        df_abl = pd.read_csv(abl_csv)
        sub_abl = df_abl[df_abl["category"] == "component_ablation"]
        plt.figure(figsize=(8, 4.5))
        configs = sub_abl["ablation_config"].unique()
        brier_vals = [sub_abl[sub_abl["ablation_config"] == c]["brier_score"].mean() for c in configs]
        plt.barh(configs, brier_vals, color="#8c564b", alpha=0.85)
        plt.xlabel("Brier Score (Lower is better)")
        plt.title("Ablation Study: Component Removal Impact")
        plt.grid(True, axis="x", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, "fig6_ablation_study.png"), dpi=300)
        plt.close()

    print(f"Paper figures successfully generated in {output_dir}")
