"""
Unit Tests for Decision-Theoretic Cost Minimization & Economic Policy.
"""

from driftguard.mitigation.economic_model import DecisionTheoreticCostModel
from driftguard.mitigation.engine import CostAwareMitigationEngine


def test_decision_theoretic_action_selection():
    # Low risk (0.01) -> CONTINUE_MONITORING
    res_low = DecisionTheoreticCostModel.evaluate_optimal_action("Finance", risk_probability=0.01)
    assert res_low["recommended_action"] == "CONTINUE_MONITORING"
    assert res_low["should_mitigate"] is False

    # High risk (0.85) -> RETRAIN_MODEL or ROLLBACK
    res_high = DecisionTheoreticCostModel.evaluate_optimal_action("Finance", risk_probability=0.85)
    assert res_high["should_mitigate"] is True
    assert res_high["recommended_action"] in ["RETRAIN_MODEL", "ROLLBACK", "SHADOW_DEPLOYMENT"]
    assert res_high["net_economic_benefit"] > 0


def test_trajectory_economic_metrics():
    probs = [0.05, 0.10, 0.40, 0.85, 0.90]
    labels = [0, 0, 0, 1, 1]

    metrics = DecisionTheoreticCostModel.evaluate_trajectory_economic_metrics("Finance", probs, labels)
    assert "total_simulated_cost" in metrics
    assert "cumulative_regret" in metrics
    assert "unnecessary_interventions" in metrics
    assert "missed_degradations" in metrics
    assert metrics["cumulative_regret"] >= 0.0


def test_cost_sensitivity_curve():
    probs = [0.1, 0.4, 0.8]
    labels = [0, 0, 1]

    curve = DecisionTheoreticCostModel.compute_cost_sensitivity_curve("Finance", probs, labels, cost_ratios=[5.0, 20.0])
    assert len(curve) == 2
    assert curve[0]["cost_ratio"] == 5.0
    assert curve[1]["cost_ratio"] == 20.0
