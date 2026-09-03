"""
True RQ3 Explanation Drift Score (EDS) Experiment Runner.
Evaluates SHAP attribution drift lead time across Scenarios A-D.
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

        model = DomainBaselineModel("Finance")
        model.fit(ref_df)

        tracker = SHAPExplanationTracker(model.model, feature_names=feature_names)
        tracker.set_reference_explanations(ref_df)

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
            t_stat_alert = None

            for i in range(0, len(stream_df) - window_size, stride):
                w_cur = stream_df.iloc[i : i + window_size]
                cur_end = i + window_size

                # EDS tracker
                eds_res = tracker.compute_eds(w_cur)
                if t_eds_alert is None and eds_res["eds_score"] > 0.15:
                    t_eds_alert = cur_end

                # Statistical KS
                vec = engine.compute_drift_vector(ref_df, w_cur)
                if t_stat_alert is None and vec["mean_ks"] > 0.15:
                    t_stat_alert = cur_end

            degradation_onset = start_idx
            eds_delay = max(0, t_eds_alert - degradation_onset) if t_eds_alert else (len(stream_df) - degradation_onset)
            stat_delay = max(0, t_stat_alert - degradation_onset) if t_stat_alert else (len(stream_df) - degradation_onset)
            eds_lead_time = max(0, stat_delay - eds_delay)

            records.append({
                "seed": seed,
                "scenario": scen,
                "eds_alert_step": t_eds_alert,
                "statistical_alert_step": t_stat_alert,
                "eds_delay": eds_delay,
                "stat_delay": stat_delay,
                "eds_lead_time_samples": eds_lead_time,
                "final_eds_score": float(np.round(eds_res["eds_score"], 4)),
                "rank_correlation": float(np.round(eds_res["rank_correlation"], 4))
            })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
