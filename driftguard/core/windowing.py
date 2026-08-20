"""
Sliding Window Processor and Streaming Buffer for DriftGuard.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd


class SlidingWindowBuffer:
    """Manages reference windows and live production streaming windows for drift detection."""

    def __init__(self, window_size: int = 500, stride: int = 50):
        self.window_size = window_size
        self.stride = stride
        self.reference_data: Optional[pd.DataFrame] = None
        self.buffer: List[Dict[str, float]] = []
        self.history_windows: List[pd.DataFrame] = []
        self.events_since_last_window = 0

    def set_reference(self, df: pd.DataFrame):
        """Set baseline reference window data."""
        self.reference_data = df.copy()

    def add_event(self, event: Dict[str, float]) -> Optional[pd.DataFrame]:
        """Add a single streaming event to the buffer. Returns a window if buffer hits stride."""
        self.buffer.append(event)
        self.events_since_last_window += 1
        
        if len(self.buffer) >= self.window_size:
            # Emit first window when buffer fills up
            if len(self.history_windows) == 0:
                self.events_since_last_window = 0
                current_window = pd.DataFrame(self.buffer[-self.window_size:])
                self.history_windows.append(current_window)
                return current_window
            
            # Emit subsequent windows only after stride number of events
            if self.events_since_last_window >= self.stride:
                self.events_since_last_window = 0
                current_window = pd.DataFrame(self.buffer[-self.window_size:])
                self.history_windows.append(current_window)
                if len(self.history_windows) > 50:
                    self.history_windows.pop(0)
                if len(self.buffer) > self.window_size * 2:
                    self.buffer = self.buffer[-self.window_size:]
                return current_window
        return None

    def get_current_window(self) -> Optional[pd.DataFrame]:
        if len(self.buffer) == 0:
            return None
        if len(self.buffer) < self.window_size:
            return pd.DataFrame(self.buffer)
        return pd.DataFrame(self.buffer[-self.window_size:])

    def get_reference_window(self) -> Optional[pd.DataFrame]:
        return self.reference_data
