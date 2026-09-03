"""
Genuine Streaming Drift Detection Baselines.
Implements:
- ADWIN (Adaptive Windowing via sliding variance-bounded sub-windows)
- KSWIN (Kolmogorov-Smirnov 2-sample sliding window test)
- Page-Hinkley (Cumulative deviation threshold detector)
- DDM (Drift Detection Method on Bernoulli error streams)
"""

from typing import Dict, Any, List, Optional
import numpy as np
from scipy.stats import ks_2samp
from driftguard.benchmark.detector_base import BaseDriftDetector


class RealADWINDetector(BaseDriftDetector):
    """
    Adaptive Windowing (ADWIN) Drift Detector.
    Maintains a dynamic sliding window and evaluates statistical differences between sub-windows.
    """

    def __init__(self, delta: float = 0.002, max_window: int = 1000):
        super().__init__(name="ADWIN", params={"delta": delta, "max_window": max_window})
        self.delta = delta
        self.max_window = max_window
        self.window: List[float] = []

    def reset(self):
        super().reset()
        self.window = []

    def update(self, val: float) -> bool:
        self.current_idx += 1
        self.window.append(float(val))
        if len(self.window) > self.max_window:
            self.window.pop(0)

        n = len(self.window)
        if n < 30:
            return False

        # Evaluate cut points
        drift_detected = False
        for split in range(15, n - 15, max(1, n // 10)):
            w0 = np.array(self.window[:split])
            w1 = np.array(self.window[split:])
            n0, n1 = len(w0), len(w1)
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps_cut = np.sqrt((1.0 / (2.0 * m)) * np.log(4.0 * n / self.delta))
            diff = abs(np.mean(w0) - np.mean(w1))

            if diff > eps_cut:
                drift_detected = True
                self.window = list(w1) # Drop older drifted sub-window
                break

        if drift_detected:
            self.record_alert(self.current_idx)
            return True
        return False


class RealKSWINDetector(BaseDriftDetector):
    """
    Kolmogorov-Smirnov 2-sample Sliding Window Detector (KSWIN).
    """

    def __init__(self, alpha: float = 0.005, window_size: int = 100, stat_size: int = 30):
        super().__init__(name="KSWIN", params={"alpha": alpha, "window_size": window_size, "stat_size": stat_size})
        self.alpha = alpha
        self.window_size = window_size
        self.stat_size = stat_size
        self.window: List[float] = []

    def reset(self):
        super().reset()
        self.window = []

    def update(self, val: float) -> bool:
        self.current_idx += 1
        self.window.append(float(val))
        if len(self.window) > self.window_size:
            self.window.pop(0)

        if len(self.window) < self.window_size:
            return False

        r_sample = self.window[:len(self.window) - self.stat_size]
        w_sample = self.window[-self.stat_size:]

        stat, p_val = ks_2samp(r_sample, w_sample)
        if p_val < self.alpha:
            self.record_alert(self.current_idx)
            self.window = self.window[-self.stat_size:]
            return True
        return False


class RealPageHinkleyDetector(BaseDriftDetector):
    """
    Page-Hinkley cumulative sum concept drift detector.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 50.0, alpha: float = 0.9999):
        super().__init__(name="PageHinkley", params={"delta": delta, "threshold": threshold, "alpha": alpha})
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.mean = 0.0
        self.n = 0

    def reset(self):
        super().reset()
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0
        self.mean = 0.0
        self.n = 0

    def update(self, val: float) -> bool:
        self.current_idx += 1
        self.n += 1
        self.mean = self.mean + (val - self.mean) / self.n
        self.cum_sum = self.cum_sum + (val - self.mean - self.delta)
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum

        ph_stat = self.cum_sum - self.min_cum_sum
        if ph_stat > self.threshold:
            self.record_alert(self.current_idx)
            self.reset()
            return True
        return False


class RealDDMDetector(BaseDriftDetector):
    """
    Drift Detection Method (DDM) for error rates.
    """

    def __init__(self, warning_level: float = 2.0, out_control_level: float = 3.0, min_instances: int = 30):
        super().__init__(name="DDM", params={"warning_level": warning_level, "out_control_level": out_control_level, "min_instances": min_instances})
        self.warning_level = warning_level
        self.out_control_level = out_control_level
        self.min_instances = min_instances
        self.m_n = 0
        self.m_p = 1.0
        self.m_s = 0.0
        self.m_psmin = float("inf")
        self.m_pmin = float("inf")
        self.m_smin = float("inf")

    def reset(self):
        super().reset()
        self.m_n = 0
        self.m_p = 1.0
        self.m_s = 0.0
        self.m_psmin = float("inf")
        self.m_pmin = float("inf")
        self.m_smin = float("inf")

    def update(self, prediction_error: float) -> bool:
        """prediction_error: 1.0 for incorrect prediction, 0.0 for correct prediction."""
        self.current_idx += 1
        self.m_n += 1
        self.m_p += (prediction_error - self.m_p) / self.m_n
        self.m_s = np.sqrt(max(1e-9, self.m_p * (1.0 - self.m_p) / self.m_n))

        if self.m_n < self.min_instances:
            return False

        if self.m_p + self.m_s < self.m_psmin:
            self.m_pmin = self.m_p
            self.m_smin = self.m_s
            self.m_psmin = self.m_p + self.m_s

        if self.m_p + self.m_s > self.m_pmin + self.out_control_level * self.m_smin:
            self.record_alert(self.current_idx)
            self.reset()
            return True
        return False
