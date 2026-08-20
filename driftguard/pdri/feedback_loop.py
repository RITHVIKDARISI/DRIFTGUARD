"""
Asynchronous Ground Truth Feedback Calibration Loop.
Updates PDRI weights dynamically as ground-truth labels arrive with delay.
"""

from typing import List, Dict, Any
import numpy as np
from driftguard.pdri.calculator import PDRICalculator
from driftguard.pdri.weight_calibrator import PDRIWeightCalibrator


class AsynchronousFeedbackLoop:
    """Buffers delayed ground truth observations and re-calibrates PDRI weights."""

    def __init__(self, model_type: str = "logistic"):
        self.calibrator = PDRIWeightCalibrator(model_type=model_type)
        self.observation_buffer: List[Dict[str, Any]] = []
        self.calibration_history: List[List[float]] = []
        self.total_received = 0
        self.new_calibration_triggered = False

    def receive_ground_truth(self, window_id: str, sub_signals: List[float], did_degrade: bool):
        """Records ground truth label for a historic window."""
        self.observation_buffer.append({
            "window_id": window_id,
            "sub_signals": sub_signals,
            "did_degrade": 1 if did_degrade else 0
        })
        self.total_received += 1
        # Prevent memory leaks by capping historical buffer
        if len(self.observation_buffer) > 100:
            self.observation_buffer.pop(0)

    def trigger_recalibration(self, calculator: PDRICalculator) -> bool:
        """Trigger re-calibration if sufficient ground truth feedback is collected."""
        # Recalibrate periodically (once every 10 steps) to save computation and prevent infinite loop fits
        if self.total_received < 10 or self.total_received % 10 != 0:
            return False

        X = np.array([obs["sub_signals"] for obs in self.observation_buffer])
        y = np.array([obs["did_degrade"] for obs in self.observation_buffer])

        new_weights = self.calibrator.calibrate(X, y)
        calculator.weights = new_weights
        self.calibration_history.append(new_weights.tolist())
        self.new_calibration_triggered = True
        # Cap calibration history to avoid memory leak
        if len(self.calibration_history) > 100:
            self.calibration_history.pop(0)
        return True
