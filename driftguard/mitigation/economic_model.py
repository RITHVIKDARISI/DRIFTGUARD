"""
Decision-Theoretic Economic Cost Optimization Model.
Decouples degradation probability estimation from financial decision rules.
Implements:
- Multi-action expected cost minimization: a* = argmin_a E[C(a, Y_{t+H})]
- Cumulative cost & regret tracking
- Cost-sensitivity sweep over C_miss / C_action ratios
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np


class DecisionTheoreticCostModel:
    """Evaluates expected decision costs and selects cost-optimal model interventions."""

    ACTIONS = [
        "CONTINUE_MONITORING",
        "INCREASE_FREQUENCY",
        "SHADOW_DEPLOYMENT",
        "RETRAIN_MODEL",
        "ROLLBACK"
    ]

    # Domain financial assumptions
    DOMAIN_COST_DEFAULTS = {
        "Finance": {"c_miss": 15000.0, "c_actions": {"CONTINUE_MONITORING": 0.0, "INCREASE_FREQUENCY": 250.0, "SHADOW_DEPLOYMENT": 750.0, "RETRAIN_MODEL": 2000.0, "ROLLBACK": 1200.0}},
        "Fraud": {"c_miss": 12000.0, "c_actions": {"CONTINUE_MONITORING": 0.0, "INCREASE_FREQUENCY": 150.0, "SHADOW_DEPLOYMENT": 500.0, "RETRAIN_MODEL": 1500.0, "ROLLBACK": 900.0}},
        "Healthcare": {"c_miss": 35000.0, "c_actions": {"CONTINUE_MONITORING": 0.0, "INCREASE_FREQUENCY": 500.0, "SHADOW_DEPLOYMENT": 1200.0, "RETRAIN_MODEL": 3500.0, "ROLLBACK": 2000.0}},
        "Transportation": {"c_miss": 5000.0, "c_actions": {"CONTINUE_MONITORING": 0.0, "INCREASE_FREQUENCY": 80.0, "SHADOW_DEPLOYMENT": 250.0, "RETRAIN_MODEL": 800.0, "ROLLBACK": 450.0}},
        "Custom": {"c_miss": 10000.0, "c_actions": {"CONTINUE_MONITORING": 0.0, "INCREASE_FREQUENCY": 200.0, "SHADOW_DEPLOYMENT": 600.0, "RETRAIN_MODEL": 1800.0, "ROLLBACK": 1000.0}}
    }

    # Action efficacy: residual failure probability factor
    ACTION_RESIDUAL_FACTORS = {
        "CONTINUE_MONITORING": 1.0,    # No reduction
        "INCREASE_FREQUENCY": 0.70,   # Earlier reaction mitigates 30% of loss
        "SHADOW_DEPLOYMENT": 0.35,    # Verified candidate mitigates 65% of loss
        "RETRAIN_MODEL": 0.05,        # Freshly retrained model eliminates 95% of drift
        "ROLLBACK": 0.15              # Restores proven baseline, eliminates 85% of drift
    }

    @classmethod
    def evaluate_optimal_action(
        cls,
        domain: str,
        risk_probability: float,
        eds_score: float = 0.0,
        custom_c_miss: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Selects a* = argmin_a (C_action(a) + P_residual(a | R_t) * C_miss).
        """
        domain_cfg = cls.DOMAIN_COST_DEFAULTS.get(domain, cls.DOMAIN_COST_DEFAULTS["Custom"])
        c_miss = custom_c_miss if custom_c_miss is not None else domain_cfg["c_miss"]
        c_actions = domain_cfg["c_actions"]

        risk_p = float(np.clip(risk_probability, 0.0, 1.0))
        expected_costs = {}

        for action in cls.ACTIONS:
            direct_cost = c_actions[action]
            residual_factor = cls.ACTION_RESIDUAL_FACTORS[action]
            residual_risk = risk_p * residual_factor
            
            # If explanation drift (EDS) is very high, prefer retraining over rollback
            eds_penalty = (eds_score * 300.0) if action == "ROLLBACK" and eds_score > 0.5 else 0.0

            total_expected_cost = direct_cost + (residual_risk * c_miss) + eds_penalty
            expected_costs[action] = float(np.round(total_expected_cost, 2))

        # Action with lowest expected cost
        best_action = min(expected_costs, key=expected_costs.get)
        do_nothing_cost = expected_costs["CONTINUE_MONITORING"]
        optimal_cost = expected_costs[best_action]
        net_expected_benefit = float(max(0.0, do_nothing_cost - optimal_cost))
        should_mitigate = (best_action != "CONTINUE_MONITORING")

        return {
            "recommended_action": best_action,
            "should_mitigate": should_mitigate,
            "risk_probability": risk_p,
            "c_miss": c_miss,
            "intervention_cost": c_actions[best_action],
            "expected_cost_inaction": do_nothing_cost,
            "expected_cost_optimal": optimal_cost,
            "net_economic_benefit": net_expected_benefit,
            "all_action_expected_costs": expected_costs
        }

    @classmethod
    def evaluate_trajectory_economic_metrics(
        cls,
        domain: str,
        risk_probabilities: List[float],
        ground_truth_degradations: List[int]
    ) -> Dict[str, Any]:
        """
        Computes cumulative cost, regret vs oracle, unnecessary interventions, and missed degradation events.
        """
        domain_cfg = cls.DOMAIN_COST_DEFAULTS.get(domain, cls.DOMAIN_COST_DEFAULTS["Custom"])
        c_miss = domain_cfg["c_miss"]
        c_actions = domain_cfg["c_actions"]

        total_cost = 0.0
        oracle_cost = 0.0
        unnecessary_interventions = 0
        missed_degradations = 0
        actions_taken = []

        for p_t, y_t in zip(risk_probabilities, ground_truth_degradations):
            decision = cls.evaluate_optimal_action(domain, p_t)
            action = decision["recommended_action"]
            actions_taken.append(action)

            # Incurred direct cost + actual outcome loss
            direct_c = c_actions[action]
            residual_loss = (c_miss * cls.ACTION_RESIDUAL_FACTORS[action]) if y_t == 1 else 0.0
            actual_step_cost = direct_c + residual_loss
            total_cost += actual_step_cost

            # Oracle with perfect foresight: if y_t == 1, retrain; if y_t == 0, continue monitoring
            if y_t == 1:
                oracle_step_cost = c_actions["RETRAIN_MODEL"] + (c_miss * cls.ACTION_RESIDUAL_FACTORS["RETRAIN_MODEL"])
            else:
                oracle_step_cost = 0.0
            oracle_cost += oracle_step_cost

            # Track errors
            if action != "CONTINUE_MONITORING" and y_t == 0:
                unnecessary_interventions += 1
            if action == "CONTINUE_MONITORING" and y_t == 1:
                missed_degradations += 1

        cumulative_regret = max(0.0, total_cost - oracle_cost)
        intervention_rate = float(np.mean([1 if a != "CONTINUE_MONITORING" else 0 for a in actions_taken]))

        return {
            "total_simulated_cost": float(np.round(total_cost, 2)),
            "oracle_cost": float(np.round(oracle_cost, 2)),
            "cumulative_regret": float(np.round(cumulative_regret, 2)),
            "unnecessary_interventions": unnecessary_interventions,
            "missed_degradations": missed_degradations,
            "intervention_rate": float(np.round(intervention_rate, 4)),
            "total_steps": len(risk_probabilities)
        }

    @classmethod
    def compute_cost_sensitivity_curve(
        cls,
        domain: str,
        risk_probabilities: List[float],
        ground_truth_degradations: List[int],
        cost_ratios: List[float] = [5.0, 10.0, 20.0, 50.0, 100.0]
    ) -> List[Dict[str, Any]]:
        """Sweeps C_miss / C_action ratio to evaluate economic sensitivity."""
        curve = []
        base_c_action = cls.DOMAIN_COST_DEFAULTS.get(domain, cls.DOMAIN_COST_DEFAULTS["Custom"])["c_actions"]["INCREASE_FREQUENCY"]

        for ratio in cost_ratios:
            c_miss = base_c_action * ratio
            domain_cfg = cls.DOMAIN_COST_DEFAULTS.get(domain, cls.DOMAIN_COST_DEFAULTS["Custom"])
            c_actions = domain_cfg["c_actions"]

            total_cost = 0.0
            for p_t, y_t in zip(risk_probabilities, ground_truth_degradations):
                decision = cls.evaluate_optimal_action(domain, p_t, custom_c_miss=c_miss)
                action = decision["recommended_action"]
                direct_c = c_actions[action]
                residual_loss = (c_miss * cls.ACTION_RESIDUAL_FACTORS[action]) if y_t == 1 else 0.0
                total_cost += direct_c + residual_loss

            curve.append({
                "cost_ratio": ratio,
                "c_miss": float(np.round(c_miss, 2)),
                "total_cost": float(np.round(total_cost, 2))
            })

        return curve
