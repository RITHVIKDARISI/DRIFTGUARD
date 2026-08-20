"""
Domain Cost Models and Economic Mitigation Decision Rule.
Decision Rule: Trigger mitigation when PDRI * C_miss > C_alert.
"""

from typing import Dict, Any, Tuple


class DomainCostModel:
    """Provides realistic domain cost parameters and evaluates economic decision criteria."""

    DOMAIN_COSTS = {
        "Finance": {
            "c_alert": 250.0,    # $250 infra / compute cost for model retraining & shadow test
            "c_miss": 12000.0,   # $12,000 estimated trading losses from unmitigated regime drift
            "currency": "USD"
        },
        "Fraud": {
            "c_alert": 150.0,    # $150 cloud compute cost
            "c_miss": 8500.0,    # $8,500 expected fraudulent transaction chargebacks missed
            "currency": "USD"
        },
        "Healthcare": {
            "c_alert": 500.0,    # $500 clinician review + retraining budget
            "c_miss": 25000.0,   # $25,000 clinical risk cost of delayed ICU outcome alert
            "currency": "USD"
        },
        "Transportation": {
            "c_alert": 80.0,     # $80 compute retraining cost
            "c_miss": 3200.0,    # $3,200 revenue loss from misallocated taxi fleet demand
            "currency": "USD"
        },
        "Custom": {
            "c_alert": 200.0,    # $200 compute / intervention budget
            "c_miss": 10000.0,   # $10,000 estimated business cost of unmitigated drift
            "currency": "USD"
        }
    }

    @classmethod
    def evaluate_economic_rule(cls, domain: str, pdri_score: float) -> Tuple[bool, float, float, float]:
        """Evaluates whether PDRI * C_miss > C_alert.
        Returns: (should_mitigate, expected_cost_of_miss, c_alert, net_benefit)
        """
        domain_name = domain.capitalize()
        if domain_name not in cls.DOMAIN_COSTS:
            print(f"[WARNING] Domain {domain_name} cost model not found. Falling back to Finance cost configuration.")
        params = cls.DOMAIN_COSTS.get(domain_name, cls.DOMAIN_COSTS["Finance"])

        c_alert = params["c_alert"]
        c_miss = params["c_miss"]

        expected_cost_miss = pdri_score * c_miss
        net_benefit = expected_cost_miss - c_alert
        should_mitigate = expected_cost_miss > c_alert

        return should_mitigate, expected_cost_miss, c_alert, net_benefit
