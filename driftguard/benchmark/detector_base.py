"""
Standardized Abstract Base Interface for Drift Detectors.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np


class BaseDriftDetector(ABC):
    """Abstract interface that all benchmark streaming drift detectors must implement."""

    def __init__(self, name: str, params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.params = params or {}
        self.alert_history: List[int] = []
        self.first_alert_idx: Optional[int] = None
        self.current_idx = 0

    @abstractmethod
    def reset(self):
        """Resets internal state, statistics, and alert histories."""
        self.alert_history = []
        self.first_alert_idx = None
        self.current_idx = 0

    @abstractmethod
    def update(self, val: float) -> bool:
        """
        Updates detector with a new stream observation.
        Returns True if drift was detected at this step, False otherwise.
        """
        pass

    def record_alert(self, step_idx: Optional[int] = None) -> bool:
        idx = step_idx if step_idx is not None else self.current_idx
        self.alert_history.append(idx)
        if self.first_alert_idx is None:
            self.first_alert_idx = idx
        return True

    def metadata(self) -> Dict[str, Any]:
        """Returns metadata manifest for scientific provenance."""
        return {
            "detector_name": self.name,
            "parameters": self.params,
            "total_alerts": len(self.alert_history),
            "first_alert_step": self.first_alert_idx,
            "alert_steps": self.alert_history
        }
