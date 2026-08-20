"""
Production Streaming Pipeline Simulator for DriftGuard.
Simulates real-time Kafka/Spark event streams and updates state.
"""

from typing import Dict, Any, List, Optional, Tuple
import time
from datetime import datetime
import pandas as pd
import numpy as np

from driftguard.core.domain_data import DomainDataGenerator
from driftguard.core.windowing import SlidingWindowBuffer
from driftguard.models.baseline_models import DomainBaselineModel
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.forecasting.cold_start import ColdStartPretrainer
from driftguard.pdri.calculator import PDRICalculator
from driftguard.eds.SHAP_tracker import SHAPExplanationTracker
from driftguard.mitigation.engine import CostAwareMitigationEngine
from driftguard.streaming.kafka_spark_connector import KafkaStreamConnector, SparkStreamingProcessor


class StreamingPipelineManager:
    """Manages real-time stream simulation and live analytics pipeline state."""

    def __init__(self, domain: str = "Finance", window_size: int = 300):
        self.domain = domain.capitalize()
        self.window_size = window_size
        self.gen = DomainDataGenerator(seed=42)

        # 0. Streaming Infrastructure (Kafka & Spark Structured Streaming Integration)
        self.kafka = KafkaStreamConnector(topic=f"driftguard_{self.domain.lower()}_topic")
        self.spark_processor = SparkStreamingProcessor(window_duration_sec=300)

        # 1. Baseline dataset & model initialization
        self.ref_df = self.gen.get_domain_dataset(self.domain, n_samples=window_size, drift=False)
        self.model = DomainBaselineModel(self.domain)
        self.model.fit(self.ref_df)

        # 2. Engines
        self.window_buffer = SlidingWindowBuffer(window_size=window_size)
        self.window_buffer.set_reference(self.ref_df)
        
        # Warm start the sliding window buffer with baseline reference data
        for _, row in self.ref_df.iterrows():
            clean_row = {k: v for k, v in row.to_dict().items() if k != "target"}
            self.window_buffer.buffer.append(clean_row)
        import pandas as pd
        self.window_buffer.history_windows.append(self.ref_df.drop(columns=["target"], errors="ignore"))
        self.window_buffer.events_since_last_window = 0

        self.drift_engine = MultiMetricDriftEngine()
        self.forecaster = ColdStartPretrainer.pretrain(self.domain)
        self.pdri_calculator = PDRICalculator()

        feature_names = [c for c in self.ref_df.columns if c != "target"]
        self.shap_tracker = SHAPExplanationTracker(self.model.model, feature_names=feature_names)
        self.shap_tracker.set_reference_explanations(self.ref_df)

        self.mitigation_engine = CostAwareMitigationEngine()

        # Stream State
        self.is_streaming = False
        self.current_drift_severity = 0.0
        self.processed_events_count = 0
        self.batch_counter = 0
        
        # Performance Tracking variables
        self.drift_norms: List[float] = []
        self.drift_history: List[List[float]] = []
        self.training_history: List[List[float]] = []
        self.last_recalibrated = "Never Recalibrated"
        self.recent_windows: List[Tuple[str, List[float], pd.DataFrame]] = []
        
        # Delayed ground truth feedback loop
        from driftguard.pdri.feedback_loop import AsynchronousFeedbackLoop
        self.feedback_loop = AsynchronousFeedbackLoop()
        
        # Baseline reference metrics
        self.ref_metrics = self.model.evaluate(self.ref_df)
        self.ref_f1 = self.ref_metrics["f1"]
        
        self.latest_state = self._get_default_state()

    def _get_default_state(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "data_source": "synthetic",
            "processed_events": self.processed_events_count,
            "drift_severity": self.current_drift_severity,
            "drift_vector": {
                "mean_ks": 0.04,
                "max_ks": 0.08,
                "mean_psi": 0.03,
                "max_psi": 0.05,
                "mmd": 0.02,
                "wasserstein": 0.04,
                "num_drifting_features": 0,
                "feature_breakdown": {}
            },
            "forecast": {
                "forecasted_drift_prob": 0.06,
                "confidence_interval": 0.04,
                "horizon": "t+1 (Next Window)"
            },
            "pdri": {
                "pdri_score": 0.08,
                "risk_band": "LOW",
                "sub_signals": {
                    "d_ks": 0.04,
                    "psi": 0.03,
                    "mmd": 0.02,
                    "wasserstein": 0.04,
                    "uncertainty": 0.02,
                    "instability": 0.05,
                    "operational_cost": 0.10,
                    "forecasted_drift": 0.06
                }
            },
            "eds": {
                "eds_score": 0.05,
                "rank_correlation": 0.98,
                "top_drifting_features": []
            },
            "mitigation": {
                "recommended_action": "CONTINUE_MONITORING",
                "should_mitigate": False,
                "expected_cost_miss": 0.0,
                "intervention_cost": 250.0,
                "net_economic_benefit": 0.0,
                "reasoning": "System Operating Normally."
            },
            "latency_metrics": {
                "pdri_latency_ms": 12.4,
                "eds_latency_ms": 145.2,
                "stream_ingest_ms": 1.2
            },
            "last_recalibrated": "Never Recalibrated",
            "insufficient_data": False,
            "accumulating_status": ""
        }

    def process_batch(self, batch_size: int = 100, drift_severity: float = 0.0) -> Dict[str, Any]:
        """Processes a streaming batch of events and updates pipeline analytics."""
        t_start = time.perf_counter()
        
        self.current_drift_severity = drift_severity
        has_drift = drift_severity > 0.01

        batch_df = self.gen.get_domain_dataset(
            self.domain, n_samples=batch_size, drift=has_drift, drift_severity=drift_severity
        )

        # 1. Active ingestion via simulated Kafka and Spark
        for _, row in batch_df.iterrows():
            self.kafka.produce_event(row.to_dict())

        consumed_events = self.kafka.consume_batch(batch_size=len(batch_df))
        spark_df = self.spark_processor.process_micro_batch(consumed_events)

        emitted_window = None
        for _, row in spark_df.iterrows():
            clean_row = {k: v for k, v in row.to_dict().items() if not k.startswith("_")}
            win = self.window_buffer.add_event(clean_row)
            if win is not None:
                emitted_window = win

        t_ingest_end = time.perf_counter()
        stream_ingest_ms = (t_ingest_end - t_start) * 1000.0

        if emitted_window is None:
            self.processed_events_count += batch_size
            self.latest_state["processed_events"] = self.processed_events_count
            self.latest_state["latency_metrics"]["stream_ingest_ms"] = stream_ingest_ms
            return self.latest_state

        cur_window = emitted_window

        t_pdri_start = time.perf_counter()

        # Compute Current Drift Vector
        drift_vec = self.drift_engine.compute_drift_vector(self.ref_df, cur_window)

        # 2. Sequence forecasting input mapping (length = 5)
        current_metrics = [drift_vec["mean_ks"], drift_vec["mean_psi"], drift_vec["mmd"], drift_vec["wasserstein"]]
        self.drift_history.append(current_metrics)
        if len(self.drift_history) > 10:
            self.drift_history.pop(0)

        # Accumulate metrics in training history for adaptation
        self.training_history.append(current_metrics)
        if len(self.training_history) > 500:
            self.training_history.pop(0)

        seq_len = 5
        if len(self.drift_history) < seq_len:
            padding = [self.drift_history[0]] * (seq_len - len(self.drift_history))
            X_seq = np.array([padding + self.drift_history])
        else:
            X_seq = np.array([self.drift_history[-seq_len:]])

        # Trigger online retraining of the forecaster every 20 batches
        if len(self.training_history) >= 20 and self.batch_counter > 0 and self.batch_counter % 20 == 0:
            X_train, Y_train = [], []
            for t in range(seq_len - 1, len(self.training_history) - 1):
                X_train.append(self.training_history[t - seq_len + 1 : t + 1])
                future_drift = self.training_history[t + 1][0]
                Y_train.append(future_drift)
            if len(X_train) > 0:
                self.forecaster.fit(np.array(X_train), np.array(Y_train))

        forecast_probs, cis = self.forecaster.predict(X_seq)
        forecast_prob = float(forecast_probs[0])
        ci_val = float(cis[0])

        # Estimate model uncertainty
        uncertainty = self.model.estimate_uncertainty(cur_window)

        # 3. Real historical stability based on Coefficient of Variation of drift norms
        norm = float(np.sqrt(
            drift_vec["mean_ks"]**2 + 
            drift_vec["mean_psi"]**2 + 
            drift_vec["mmd"]**2 + 
            drift_vec["wasserstein"]**2
        ))
        self.drift_norms.append(norm)
        if len(self.drift_norms) > 15:
            self.drift_norms.pop(0)

        if len(self.drift_norms) >= 3:
            mu = float(np.mean(self.drift_norms))
            sigma = float(np.std(self.drift_norms))
            cv = (sigma / mu) if mu > 1e-5 else 0.0
            historical_stability = float(np.clip(1.0 - cv, 0.0, 1.0))
        else:
            historical_stability = 0.85

        # 4. Domain operational cost norm extraction
        from driftguard.mitigation.cost_model import DomainCostModel
        params = DomainCostModel.DOMAIN_COSTS.get(self.domain, DomainCostModel.DOMAIN_COSTS["Finance"])
        operational_cost_norm = float(params["c_miss"] / 25000.0)

        # Calculate PDRI
        pdri_res = self.pdri_calculator.compute_pdri(
            d_ks=drift_vec["mean_ks"],
            psi=drift_vec["mean_psi"],
            mmd=drift_vec["mmd"],
            wasserstein=drift_vec["wasserstein"],
            uncertainty=uncertainty,
            historical_stability=historical_stability,
            operational_cost_norm=operational_cost_norm,
            forecasted_drift_prob=forecast_prob
        )
        
        t_pdri_end = time.perf_counter()
        pdri_latency_ms = (t_pdri_end - t_pdri_start) * 1000.0

        # 5. Asynchronous Feedback Loop Calibration
        sub_signals = [
            pdri_res["sub_signals"]["d_ks"],
            pdri_res["sub_signals"]["psi"],
            pdri_res["sub_signals"]["mmd"],
            pdri_res["sub_signals"]["wasserstein"],
            pdri_res["sub_signals"]["uncertainty"],
            pdri_res["sub_signals"]["instability"],
            pdri_res["sub_signals"]["operational_cost"],
            pdri_res["sub_signals"]["forecasted_drift"]
        ]
        window_id = f"win_{self.processed_events_count}"
        self.recent_windows.append((window_id, sub_signals, cur_window.copy()))

        if len(self.recent_windows) >= 4:
            delayed_id, delayed_sub_signals, delayed_window_df = self.recent_windows.pop(0)
            delayed_metrics = self.model.evaluate(delayed_window_df)
            delayed_f1 = delayed_metrics["f1"]
            did_degrade = delayed_f1 < (self.ref_f1 - 0.1)

            self.feedback_loop.receive_ground_truth(delayed_id, delayed_sub_signals, did_degrade)
            did_recalibrate = self.feedback_loop.trigger_recalibration(self.pdri_calculator)
            if did_recalibrate:
                self.last_recalibrated = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')

        # 6. Explanation Drift Score (EDS)
        t_eds_start = time.perf_counter()
        eds_res = self.shap_tracker.compute_eds(cur_window)
        t_eds_end = time.perf_counter()
        eds_latency_ms = (t_eds_end - t_eds_start) * 1000.0

        # Cost-Aware Mitigation
        self.batch_counter += 1
        mitigation_res = self.mitigation_engine.select_mitigation(
            self.domain, pdri_res["pdri_score"], eds_res["eds_score"], step=self.batch_counter
        )

        self.processed_events_count += batch_size

        self.latest_state = {
            "domain": self.domain,
            "data_source": self.gen.last_data_source,
            "processed_events": self.processed_events_count,
            "drift_severity": self.current_drift_severity,
            "drift_vector": drift_vec,
            "forecast": {
                "forecasted_drift_prob": forecast_prob,
                "confidence_interval": ci_val,
                "horizon": "t+1 (Next Window)"
            },
            "pdri": pdri_res,
            "eds": eds_res,
            "mitigation": mitigation_res,
            "latency_metrics": {
                "pdri_latency_ms": float(round(pdri_latency_ms, 2)),
                "eds_latency_ms": float(round(eds_latency_ms, 2)),
                "stream_ingest_ms": float(round(stream_ingest_ms, 2))
            },
            "last_recalibrated": self.last_recalibrated,
            "insufficient_data": False
        }
        return self.latest_state
