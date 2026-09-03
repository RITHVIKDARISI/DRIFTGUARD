"""
True RQ4 Economic Decision Policy Experiment Runner.
Compares DriftGuard Decision-Theoretic Policy against baseline MLOps policies across cost ratios.
Saves raw experiment rows to results/raw/rq4_economic_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import numpy as np
import pandas as pd

from driftguard.mitigation.economic_model import DecisionTheoreticCostModel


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
        np.random.seed(seed)
        # Generate simulated stream of risk probabilities and binary degradation ground truths
        N_steps = 100
        # Phase 1: low risk (steps 0-40)
        probs_p1 = np.random.uniform(0.02, 0.15, size=40)
        labels_p1 = np.zeros(40, dtype=int)

        # Phase 2: high risk (steps 40-100)
        probs_p2 = np.random.uniform(0.60, 0.95, size=60)
        labels_p2 = np.random.choice([0, 1], p=[0.1, 0.9], size=60)

        risk_probs = np.concatenate([probs_p1, probs_p2])
        labels = np.concatenate([labels_p1, labels_p2])

        for domain in domains:
            domain_cfg = DecisionTheoreticCostModel.DOMAIN_COST_DEFAULTS.get(domain, DecisionTheoreticCostModel.DOMAIN_COST_DEFAULTS["Finance"])
            c_miss = domain_cfg["c_miss"]
            c_actions = domain_cfg["c_actions"]

            # Policies to evaluate:
            # 1. DriftGuard Decision-Theoretic Policy
            # 2. Never Intervene Policy
            # 3. Always Retrain Policy
            # 4. Fixed Threshold Policy (threshold = 0.5)
            # 5. Reactive Policy (fires only after degradation occurs)

            policies = ["DriftGuard_Economic", "Never_Intervene", "Always_Retrain", "Fixed_Threshold_0.5", "Reactive_Policy"]

            for pol in policies:
                total_cost = 0.0
                oracle_cost = 0.0
                unnecessary_interventions = 0
                missed_degradations = 0

                for p_t, y_t in zip(risk_probs, labels):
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

                    # Oracle: retrain only when y_t == 1, else continue monitoring
                    oracle_step = (c_actions["RETRAIN_MODEL"] + c_miss * DecisionTheoreticCostModel.ACTION_RESIDUAL_FACTORS["RETRAIN_MODEL"]) if y_t == 1 else 0.0
                    oracle_cost += oracle_step

                    if action != "CONTINUE_MONITORING" and y_t == 0:
                        unnecessary_interventions += 1
                    if action == "CONTINUE_MONITORING" and y_t == 1:
                        missed_degradations += 1

                regret = max(0.0, total_cost - oracle_cost)

                records.append({
                    "seed": seed,
                    "domain": domain,
                    "policy": pol,
                    "total_cost_usd": float(np.round(total_cost, 2)),
                    "oracle_cost_usd": float(np.round(oracle_cost, 2)),
                    "cumulative_regret_usd": float(np.round(regret, 2)),
                    "unnecessary_interventions": unnecessary_interventions,
                    "missed_degradations": missed_degradations
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
