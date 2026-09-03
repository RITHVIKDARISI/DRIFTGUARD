"""
Rebuilt RQ4 Economic Decision Policy Experiment Runner (Prompt 9).
Evaluates DriftGuard Decision-Theoretic Policy on actual held-out risk probability predictions and measured degradation labels.
Compares normalized operational cost and cumulative regret against baseline MLOps policies across cost-ratio sensitivity grids.
Saves raw experiment rows to results/raw/rq4_economic_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import numpy as np
import pandas as pd

from driftguard.mitigation.economic_model import DecisionTheoreticCostModel
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.pdri.calibrated_pdri import CalibratedPDRI
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker
from driftguard.risk.signal_extractor import RiskSignalExtractor


def run_rq4_experiment(
    domains: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_csv: str = "results/raw/rq4_economic_raw.csv"
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    domains = domains or ["Finance", "Fraud", "Healthcare", "Transportation"]
    seeds = seeds or [42, 43, 44]

    records = []

    for seed in seeds:
        for domain in domains:
            gen = DomainDataGenerator(seed=seed)
            ref_df = gen.get_domain_dataset(domain, n_samples=500, drift=False)
            train_stream_df = gen.get_domain_dataset(domain, n_samples=800, drift=True, drift_severity=1.0)
            test_stream_df = gen.get_domain_dataset(domain, n_samples=1000, drift=True, drift_severity=1.2)

            feature_cols = [c for c in ref_df.columns if c not in ["target", "label", "timestamp"]]
            target_col = "target" if "target" in ref_df.columns else "label"

            # 1. Tracker & Signal Extractor
            tracker = WindowPerformanceTracker(task_type="classification", metric_name="f1", degradation_threshold=0.08, random_state=seed)
            tracker.fit_reference(ref_df[feature_cols].values, ref_df[target_col].values)
            extractor = RiskSignalExtractor(ref_df, downstream_model=tracker.downstream_model, feature_names=feature_cols, random_state=seed)

            window_size = 150
            stride = 25
            horizon_steps = 2

            # Train stream features & labels
            train_features = []
            train_metrics = []
            train_delayed = []
            for i in range(0, len(train_stream_df) - window_size, stride):
                cur_w = train_stream_df.iloc[i : i + window_size]
                signals = extractor.extract_window_signals(cur_w, delayed_metric_history=train_delayed)
                train_features.append(extractor.signals_to_array(signals))
                m = tracker.evaluate_window(cur_w[feature_cols].values, cur_w[target_col].values)
                train_metrics.append(m)
                if len(train_metrics) >= 4:
                    train_delayed.append(train_metrics[-4])

            _, train_y_all, _ = tracker.build_future_degradation_labels(train_metrics, forecast_horizon=horizon_steps)
            valid_train_len = len(train_metrics) - horizon_steps
            X_train_full = np.array(train_features[:valid_train_len])
            y_train_full = train_y_all[:valid_train_len]

            n_tr = int(len(X_train_full) * 0.70)
            X_train, y_train = X_train_full[:n_tr], y_train_full[:n_tr]
            X_val, y_val = X_train_full[n_tr:], y_train_full[n_tr:]
            if len(np.unique(y_val)) < 2:
                X_val, y_val = X_train_full, y_train_full

            # Test stream features & labels
            test_features = []
            test_metrics = []
            test_delayed = []
            for i in range(0, len(test_stream_df) - window_size, stride):
                cur_w = test_stream_df.iloc[i : i + window_size]
                signals = extractor.extract_window_signals(cur_w, delayed_metric_history=test_delayed)
                test_features.append(extractor.signals_to_array(signals))
                m = tracker.evaluate_window(cur_w[feature_cols].values, cur_w[target_col].values)
                test_metrics.append(m)
                if len(test_metrics) >= 4:
                    test_delayed.append(test_metrics[-4])

            _, test_y_all, _ = tracker.build_future_degradation_labels(test_metrics, forecast_horizon=horizon_steps)
            valid_test_len = len(test_metrics) - horizon_steps
            X_test = np.array(test_features[:valid_test_len])
            y_test = test_y_all[:valid_test_len]

            # Generate real held-out degradation risk probability predictions R_t
            calib_pdri = CalibratedPDRI(base_estimator="logistic", calibration_method="sigmoid")
            calib_pdri.fit_and_calibrate(X_train, y_train, X_val, y_val)
            held_out_risk_probs = calib_pdri.estimate_risk_probability(X_test)
            held_out_labels = y_test

            domain_cfg = DecisionTheoreticCostModel.DOMAIN_COST_DEFAULTS.get(domain, DecisionTheoreticCostModel.DOMAIN_COST_DEFAULTS["Finance"])
            c_miss = domain_cfg["c_miss"]
            c_actions = domain_cfg["c_actions"]

            policies = ["DriftGuard_Economic", "Never_Intervene", "Always_Retrain", "Fixed_Threshold_0.5", "Reactive_Policy"]

            for pol in policies:
                total_cost = 0.0
                oracle_cost = 0.0
                unnecessary_interventions = 0
                missed_degradations = 0

                for p_t, y_t in zip(held_out_risk_probs, held_out_labels):
                    if pol == "DriftGuard_Economic":
                        action = DecisionTheoreticCostModel.evaluate_optimal_action(domain, p_t)["recommended_action"]
                    elif pol == "Never_Intervene":
                        action = "CONTINUE_MONITORING"
                    elif pol == "Always_Retrain":
                        action = "RETRAIN_MODEL"
                    elif pol == "Fixed_Threshold_0.5":
                        action = "RETRAIN_MODEL" if p_t > 0.5 else "CONTINUE_MONITORING"
                    elif pol == "Reactive_Policy":
                        action = "RETRAIN_MODEL" if y_t == 1 else "CONTINUE_MONITORING"

                    direct_c = c_actions[action]
                    residual_loss = (c_miss * DecisionTheoreticCostModel.ACTION_RESIDUAL_FACTORS[action]) if y_t == 1 else 0.0
                    total_cost += direct_c + residual_loss

                    # Oracle: retrain only when y_t == 1
                    oracle_step = (c_actions["RETRAIN_MODEL"] + c_miss * DecisionTheoreticCostModel.ACTION_RESIDUAL_FACTORS["RETRAIN_MODEL"]) if y_t == 1 else 0.0
                    oracle_cost += oracle_step

                    if action != "CONTINUE_MONITORING" and y_t == 0:
                        unnecessary_interventions += 1
                    if action == "CONTINUE_MONITORING" and y_t == 1:
                        missed_degradations += 1

                regret = max(0.0, total_cost - oracle_cost)
                normalized_cost = total_cost / max(1.0, oracle_cost)

                records.append({
                    "seed": seed,
                    "domain": domain,
                    "policy": pol,
                    "total_cost_usd": float(np.round(total_cost, 2)),
                    "oracle_cost_usd": float(np.round(oracle_cost, 2)),
                    "normalized_cost_ratio": float(np.round(normalized_cost, 4)),
                    "cumulative_regret_usd": float(np.round(regret, 2)),
                    "unnecessary_interventions": unnecessary_interventions,
                    "missed_degradations": missed_degradations,
                    "test_steps": len(held_out_labels)
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
