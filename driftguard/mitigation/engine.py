"""
Cost-Aware Adaptive Mitigation Engine.
Selects optimal MLOps mitigation action based on economic decision rule and risk severity.
"""

from typing import Dict, Any, Optional
from driftguard.mitigation.cost_model import DomainCostModel
from driftguard.mitigation.economic_model import DecisionTheoreticCostModel
from driftguard.mitigation.alerts import AlertNotificationDispatcher


class CostAwareMitigationEngine:
    """Recommends cost-optimal mitigation action based on decision-theoretic cost minimization."""

    ACTIONS = DecisionTheoreticCostModel.ACTIONS

    def __init__(self, cooldown_steps: int = 5):
        self.alert_dispatcher = AlertNotificationDispatcher()
        self.cooldown_steps = cooldown_steps
        self.last_alert_step: Dict[str, int] = {}
        self.current_step = 0

    def select_mitigation(self, domain: str, pdri_score: float, eds_score: float = 0.0, step: Optional[int] = None) -> Dict[str, Any]:
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1

        decision = DecisionTheoreticCostModel.evaluate_optimal_action(
            domain=domain,
            risk_probability=pdri_score,
            eds_score=eds_score
        )

        action = decision["recommended_action"]
        should_mitigate = decision["should_mitigate"]
        expected_cost_miss = decision["expected_cost_inaction"]
        c_alert = decision["intervention_cost"]
        net_benefit = decision["net_economic_benefit"]

        if not should_mitigate:
            reason = f"Decision-theoretic optimal action is CONTINUE_MONITORING (Expected cost ${expected_cost_miss:.2f} <= intervention cost)."
        else:
            reason = f"Decision-theoretic optimal action is {action} (Net benefit ${net_benefit:.2f})."

        # Evaluate cooldown logic
        last_step = self.last_alert_step.get(domain, -9999)
        in_cooldown = (self.current_step - last_step) < self.cooldown_steps

        res = {
            "recommended_action": action,
            "should_mitigate": should_mitigate,
            "in_cooldown": in_cooldown,
            "pdri_score": pdri_score,
            "eds_score": eds_score,
            "expected_cost_miss": float(expected_cost_miss),
            "intervention_cost": float(c_alert),
            "net_economic_benefit": float(max(net_benefit, 0.0)),
            "reasoning": reason
        }

        # Trigger email / webhook alert dispatcher if mitigation rule fires AND not in cooldown
        if should_mitigate:
            if not in_cooldown:
                alert_payload = self.alert_dispatcher.dispatch_mitigation_alert(
                    domain=domain, pdri_score=pdri_score, eds_score=eds_score, mitigation_res=res
                )
                res["alert_dispatched"] = True
                res["alert_id"] = alert_payload["id"]
                self.last_alert_step[domain] = self.current_step
            else:
                res["alert_dispatched"] = False
                res["reasoning"] += " [ALERT COOLDOWN ACTIVE - NOTIFICATION SUPPRESSED]"

        return res
