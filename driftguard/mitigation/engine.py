"""
Cost-Aware Adaptive Mitigation Engine.
Selects optimal MLOps mitigation action based on economic decision rule and risk severity.
"""

from typing import Dict, Any, Optional
from driftguard.mitigation.cost_model import DomainCostModel
from driftguard.mitigation.alerts import AlertNotificationDispatcher


class CostAwareMitigationEngine:
    """Recommends cost-optimal mitigation action based on PDRI and economic decision rule."""

    ACTIONS = [
        "CONTINUE_MONITORING",
        "INCREASE_FREQUENCY",
        "SHADOW_DEPLOYMENT",
        "RETRAIN_MODEL",
        "ROLLBACK"
    ]

    def __init__(self, cooldown_steps: int = 5):
        self.alert_dispatcher = AlertNotificationDispatcher()
        self.cooldown_steps = cooldown_steps
        self.last_alert_step: Dict[str, int] = {}
        self.current_step = 0

    def select_mitigation(self, domain: str, pdri_score: float, eds_score: float, step: Optional[int] = None) -> Dict[str, Any]:
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1

        should_mitigate, expected_cost_miss, c_alert, net_benefit = DomainCostModel.evaluate_economic_rule(domain, pdri_score)

        from driftguard.pdri.calculator import PDRICalculator
        low_t = PDRICalculator.LOW_THRESHOLD
        medium_t = PDRICalculator.MEDIUM_THRESHOLD

        if not should_mitigate:
            if pdri_score < low_t:
                action = "CONTINUE_MONITORING"
                reason = f"PDRI is in low risk band (< {low_t}). Monitoring at standard interval."
            else:
                action = "INCREASE_FREQUENCY"
                reason = "PDRI elevated but expected cost of failure does not yet exceed intervention cost."
        else:
            if pdri_score < medium_t:
                action = "INCREASE_FREQUENCY"
                reason = f"Economic threshold exceeded (Expected Loss ${expected_cost_miss:.2f} > Cost ${c_alert:.2f}). Increasing sampling rate."
            elif pdri_score < 0.75:
                action = "SHADOW_DEPLOYMENT"
                reason = f"Moderate-High PDRI ({pdri_score:.2f}). Triggering candidate model shadow deployment."
            elif eds_score > 0.6:
                action = "RETRAIN_MODEL"
                reason = f"High PDRI ({pdri_score:.2f}) with significant SHAP Explanation Drift (EDS {eds_score:.2f}). Automated model retraining triggered."
            else:
                action = "ROLLBACK"
                reason = f"Severe PDRI ({pdri_score:.2f}). Immediate rollback to previously stable model checkpoint recommended."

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
