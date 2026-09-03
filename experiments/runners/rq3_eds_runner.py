"""
Rebuilt RQ3 Explanation Drift Score (EDS) Experiment Runner (Prompt 6).
Evaluates SHAP attribution drift and early warning lead times relative to measured persistent performance degradation onset t_deg.
Allows unconstrained positive and negative lead times.
Saves raw experiment rows to results/raw/rq3_eds_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import numpy as np
import pandas as pd

from driftguard.benchmark.controlled_drift_generator import ControlledDriftGenerator
from driftguard.eds.SHAP_tracker import SHAPExplanationTracker
from driftguard.models.baseline_models import DomainBaselineModel
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker


def run_rq3_experiment(
    scenarios: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_csv: str = "results/raw/rq3_eds_raw.csv"
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    scenarios = scenarios or ["Scenario_A_Covariate", "Scenario_B_Concept", "Scenario_C_Attribution_Shift", "Scenario_D_Stationary"]
    seeds = seeds or [42, 43, 44]

    records = []

    for seed in seeds:
        gen = ControlledDriftGenerator(seed=seed)
        ref_df = gen.generate_base_data(n_samples=500)
        feature_names = [c for c in ref_df.columns if c != "target"]

        # 1. Downstream model & performance tracker
        tracker = WindowPerformanceTracker(task_type="classification", metric_name="f1", degradation_threshold=0.08, random_state=seed)
        tracker.fit_reference(ref_df[feature_names].values, ref_df["target"].values)

        # 2. SHAP Explanation Tracker
        shap_tracker = SHAPExplanationTracker(tracker.downstream_model, feature_names=feature_names, sample_size=100)
        shap_tracker.set_reference_explanations(ref_df)

        for scen in scenarios:
            start_idx = 400
            end_idx = 800

            if scen == "Scenario_A_Covariate":
                stream_df, _ = gen.generate_stream("covariate", n_samples=1000, start_index=start_idx, end_index=end_idx, severity=1.5)
            elif scen == "Scenario_B_Concept":
                stream_df, _ = gen.generate_stream("concept", n_samples=1000, start_index=start_idx, end_index=end_idx, severity=1.5)
            elif scen == "Scenario_C_Attribution_Shift":
                stream_df, _ = gen.generate_stream("correlation_structure", n_samples=1000, start_index=start_idx, end_index=end_idx, severity=1.5)
            else:
                stream_df, _ = gen.generate_stream("noisy_fluctuation", n_samples=1000, start_index=start_idx, end_index=end_idx, severity=0.2)

            engine = MultiMetricDriftEngine()
            window_size = 150
            stride = 20

            t_eds_alert = None
            t_shap_w_alert = None
            t_rank_alert = None
            t_ks_alert = None
            t_psi_alert = None

            window_metrics = []
            window_ends = []

            for i in range(0, len(stream_df) - window_size, stride):
                w_cur = stream_df.iloc[i : i + window_size]
                cur_end = i + window_size
                window_ends.append(cur_end)

                # Track downstream performance
                m = tracker.evaluate_window(w_cur[feature_names].values, w_cur["target"].values)
                window_metrics.append(m)

                # Compute EDS & subcomponents
                eds_res = shap_tracker.compute_eds(w_cur)
                eds_score = eds_res["eds_score"]
                shap_w = eds_res.get("mean_shap_wasserstein", 0.0)
                rank_instability = 1.0 - eds_res.get("rank_correlation", 1.0)

                if t_eds_alert is None and eds_score > 0.15:
                    t_eds_alert = cur_end
                if t_shap_w_alert is None and shap_w > 0.08:
                    t_shap_w_alert = cur_end
                if t_rank_alert is None and rank_instability > 0.20:
                    t_rank_alert = cur_end

                # Statistical KS & PSI
                vec = engine.compute_drift_vector(ref_df, w_cur)
                if t_ks_alert is None and vec["mean_ks"] > 0.15:
                    t_ks_alert = cur_end
                if t_psi_alert is None and vec["mean_psi"] > 0.15:
                    t_psi_alert = cur_end

            # Determine persistent performance degradation onset t_deg (Prompt 6)
            _, _, t_deg_win = tracker.build_future_degradation_labels(window_metrics, forecast_horizon=1)
            t_degradation = window_ends[t_deg_win] if t_deg_win is not None else 1000

            # Unconstrained Lead times (positive = alert fires before degradation, negative = alert fires after)
            lead_eds = (t_degradation - t_eds_alert) if t_eds_alert is not None else (t_degradation - 1000)
            lead_ks = (t_degradation - t_ks_alert) if t_ks_alert is not None else (t_degradation - 1000)
            lead_psi = (t_degradation - t_psi_alert) if t_psi_alert is not None else (t_degradation - 1000)
            lead_shap_w = (t_degradation - t_shap_w_alert) if t_shap_w_alert is not None else (t_degradation - 1000)
            lead_rank = (t_degradation - t_rank_alert) if t_rank_alert is not None else (t_degradation - 1000)

            records.append({
                "seed": seed,
                "scenario": scen,
                "t_degradation_onset": t_degradation,
                "t_eds_alert": t_eds_alert,
                "t_ks_alert": t_ks_alert,
                "t_psi_alert": t_psi_alert,
                "lead_time_eds": int(lead_eds),
                "lead_time_ks": int(lead_ks),
                "lead_time_psi": int(lead_psi),
                "lead_time_shap_wasserstein": int(lead_shap_w),
                "lead_time_rank_instability": int(lead_rank),
                "final_eds_score": float(np.round(eds_res["eds_score"], 4)),
                "rank_correlation": float(np.round(eds_res["rank_correlation"], 4))
            })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
