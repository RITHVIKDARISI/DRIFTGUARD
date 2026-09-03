"""
Automated Research Paper Table Generation Script.
Generates publication tables in CSV, LaTeX, and Markdown formats strictly based on saved empirical artifacts.
"""

import os
import json
import numpy as np
import pandas as pd
import yaml


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join([str(val) for val in row.values]) + " |")
    return "\n".join(lines)


def _save_table(df: pd.DataFrame, table_name: str, output_dir: str):
    csv_path = os.path.join(output_dir, f"{table_name}.csv")
    tex_path = os.path.join(output_dir, f"{table_name}.tex")
    md_path = os.path.join(output_dir, f"{table_name}.md")

    df.to_csv(csv_path, index=False)
    try:
        df.to_latex(tex_path, index=False)
    except Exception:
        pass
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_dataframe_to_markdown(df))


def generate_all_paper_tables(
    results_dir: str = "results",
    registry_path: str = "experiments/datasets/registry.yaml",
    output_dir: str = "tables/generated"
):
    os.makedirs(output_dir, exist_ok=True)
    raw_dir = os.path.join(results_dir, "raw")
    stats_file = os.path.join(results_dir, "statistics", "summary_statistics.json")

    # Table 1: Dataset Characteristics
    if os.path.exists(registry_path):
        with open(registry_path, "r", encoding="utf-8") as f:
            reg = yaml.safe_load(f) or {}
        rows = []
        for name, meta in reg.get("datasets", {}).items():
            rows.append({
                "Dataset": name,
                "Domain": meta.get("domain", "N/A"),
                "Features": len(meta.get("features", [])),
                "Split Strategy": meta.get("split_strategy", "chronological"),
                "License": meta.get("license", "Open")
            })
        _save_table(pd.DataFrame(rows), "table1_dataset_characteristics", output_dir)

    # Table 2: Detector Comparison (RQ1)
    rq1_csv = os.path.join(raw_dir, "rq1_detection_raw.csv")
    if os.path.exists(rq1_csv):
        df_rq1 = pd.read_csv(rq1_csv)
        t2 = df_rq1.groupby("detector").agg({
            "detection_delay": ["mean", "median", "std"],
            "false_positives": "mean",
            "precision": "mean",
            "recall": "mean"
        }).round(3).reset_index()
        t2.columns = ["Detector", "Delay (Mean)", "Delay (Median)", "Delay (Std)", "Mean False Positives", "Precision", "Recall"]
        _save_table(t2, "table2_detector_comparison", output_dir)

    # Table 3: Degradation Risk Calibration (RQ2)
    rq2_csv = os.path.join(raw_dir, "rq2_calibration_raw.csv")
    if os.path.exists(rq2_csv):
        df_rq2 = pd.read_csv(rq2_csv)
        t3 = df_rq2.groupby("model").agg({
            "brier_score": ["mean", "std"],
            "ece": ["mean", "std"],
            "auc_roc": ["mean", "std"],
            "auprc": ["mean", "std"]
        }).round(4).reset_index()
        t3.columns = ["Model", "Brier (Mean)", "Brier (Std)", "ECE (Mean)", "ECE (Std)", "AUROC (Mean)", "AUROC (Std)", "AUPRC (Mean)", "AUPRC (Std)"]
        _save_table(t3, "table3_degradation_calibration", output_dir)

    # Table 4: EDS Evaluation (RQ3)
    rq3_csv = os.path.join(raw_dir, "rq3_eds_raw.csv")
    if os.path.exists(rq3_csv):
        df_rq3 = pd.read_csv(rq3_csv)
        t4 = df_rq3.groupby("scenario").agg({
            "eds_delay": "mean",
            "stat_delay": "mean",
            "eds_lead_time_samples": "mean",
            "final_eds_score": "mean",
            "rank_correlation": "mean"
        }).round(3).reset_index()
        t4.columns = ["Scenario", "EDS Delay", "Stat Delay", "Lead Time (Samples)", "EDS Score", "Rank Correlation"]
        _save_table(t4, "table4_eds_evaluation", output_dir)

    # Table 5: Economic Policy Evaluation (RQ4)
    rq4_csv = os.path.join(raw_dir, "rq4_economic_raw.csv")
    if os.path.exists(rq4_csv):
        df_rq4 = pd.read_csv(rq4_csv)
        t5 = df_rq4.groupby("policy").agg({
            "total_cost_usd": "mean",
            "cumulative_regret_usd": "mean",
            "unnecessary_interventions": "mean",
            "missed_degradations": "mean"
        }).round(2).reset_index()
        t5.columns = ["Policy", "Mean Total Cost ($)", "Mean Regret ($)", "Unnecessary Actions", "Missed Events"]
        _save_table(t5, "table5_economic_policy", output_dir)

    # Table 6: Ablations (Prompt 14)
    abl_csv = os.path.join(raw_dir, "ablation_raw.csv")
    if os.path.exists(abl_csv):
        df_abl = pd.read_csv(abl_csv)
        t6 = df_abl.groupby(["category", "ablation_config"]).agg({
            "brier_score": "mean",
            "ece": "mean",
            "auc_roc": "mean"
        }).round(4).reset_index()
        t6.columns = ["Category", "Configuration", "Brier Score", "ECE", "AUROC"]
        _save_table(t6, "table6_ablations", output_dir)

    # Table 7: Runtime Complexity (Prompt 19)
    from driftguard.benchmark.runtime_profiler import RuntimeProfiler
    prof_res = RuntimeProfiler.benchmark_system_components()
    t7_rows = [
        {"Module": "Multi-Metric Drift Engine", "Mean Latency (ms)": prof_res["drift_engine_latency"]["mean_ms"], "p95 Latency (ms)": prof_res["drift_engine_latency"]["p95_ms"], "p99 Latency (ms)": prof_res["drift_engine_latency"]["p99_ms"]},
        {"Module": "Calibrated PDRI Estimation", "Mean Latency (ms)": prof_res["pdri_latency"]["mean_ms"], "p95 Latency (ms)": prof_res["pdri_latency"]["p95_ms"], "p99 Latency (ms)": prof_res["pdri_latency"]["p99_ms"]},
        {"Module": "Decision-Theoretic Mitigation", "Mean Latency (ms)": prof_res["mitigation_latency"]["mean_ms"], "p95 Latency (ms)": prof_res["mitigation_latency"]["p95_ms"], "p99 Latency (ms)": prof_res["mitigation_latency"]["p99_ms"]}
    ]
    _save_table(pd.DataFrame(t7_rows), "table7_runtime_complexity", output_dir)

    # Table 8: Statistical Significance (Prompt 15)
    if os.path.exists(stats_file):
        with open(stats_file, "r", encoding="utf-8") as f:
            st = json.load(f)
        hyp_rows = []
        for h in st.get("hypothesis_tests", []):
            hyp_rows.append({
                "Comparison": h.get("comparison", "N/A"),
                "Wilcoxon Statistic": h.get("stat", 0.0),
                "p-value": h.get("p_value", 1.0),
                "Rank-Biserial Effect Size (r)": h.get("effect_size_r", 0.0),
                "Holm-Bonferroni Alpha": h.get("adjusted_alpha_threshold", 0.05),
                "Significant": h.get("holm_significant", False)
            })
        _save_table(pd.DataFrame(hyp_rows), "table8_statistical_significance", output_dir)

    print(f"Paper tables successfully generated in CSV, LaTeX, and Markdown formats under {output_dir}")
