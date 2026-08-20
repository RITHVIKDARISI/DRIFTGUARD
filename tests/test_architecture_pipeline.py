"""
End-to-End Architecture Verification Tests for DriftGuard v2.0 Platform.
Verifies historical data -> Kafka/Spark ingestion -> Sliding Window -> Multi-Metric & Baseline Model
-> Forecasting & SHAP/EDS -> PDRI Engine -> Cost-Aware Mitigation & Alert Dispatcher -> DB Persistence.
"""

import pandas as pd
import numpy as np

from driftguard.streaming.kafka_spark_connector import KafkaStreamConnector, SparkStreamingProcessor
from driftguard.streaming.pipeline import StreamingPipelineManager
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.forecasting.cold_start import ColdStartPretrainer
from driftguard.pdri.calculator import PDRICalculator
from driftguard.eds.SHAP_tracker import SHAPExplanationTracker
from driftguard.mitigation.engine import CostAwareMitigationEngine
from driftguard.mitigation.alerts import AlertNotificationDispatcher
from driftguard.db.database import get_db, SessionLocal, engine, Base
from driftguard.db.models import DomainDatasetRecord, DriftEventRecord, SlaViolationRecord, PdriCalibrationRecord


def test_kafka_spark_connector_ingestion():
    """Test 1: Apache Kafka broker simulation and Spark Structured Streaming micro-batching."""
    kafka = KafkaStreamConnector(topic="test_drift_topic")
    spark = SparkStreamingProcessor(window_duration_sec=300)

    # Produce events to Kafka topic
    for i in range(50):
        kafka.produce_event({"feature_a": i * 0.1, "feature_b": i * 0.2, "target": i % 2})

    consumed = kafka.consume_batch(batch_size=50)
    assert len(consumed) == 50

    spark_df = spark.process_micro_batch(consumed)
    assert isinstance(spark_df, pd.DataFrame)
    assert len(spark_df) == 50
    assert "_spark_micro_batch_id" in spark_df.columns


def test_full_system_architecture_pipeline():
    """Test 2: Complete end-to-end architecture pipeline flow."""
    manager = StreamingPipelineManager(domain="Finance", window_size=200)

    # Step 1: Run baseline batch (low drift)
    state_normal = manager.process_batch(batch_size=100, drift_severity=0.0)
    assert state_normal["domain"] == "Finance"
    assert state_normal["pdri"]["risk_band"] in ["LOW", "MEDIUM"]

    # Reset cooldown steps to guarantee alert dispatch on drift injection
    manager.mitigation_engine.last_alert_step = {}

    # Step 2: Inject high drift severity (simulate distribution shift)
    state_drifted = manager.process_batch(batch_size=200, drift_severity=0.85)

    # Verify Multi-Metric Drift Engine
    assert "mean_ks" in state_drifted["drift_vector"]
    assert "mean_psi" in state_drifted["drift_vector"]

    # Verify Drift Forecasting Model
    assert "forecasted_drift_prob" in state_drifted["forecast"]

    # Verify PDRI Engine
    assert state_drifted["pdri"]["pdri_score"] > 0.0

    # Verify SHAP / EDS Monitor
    assert "eds_score" in state_drifted["eds"]

    # Verify Cost-Aware Mitigation & Alert Dispatcher
    mitigation = state_drifted["mitigation"]
    assert "recommended_action" in mitigation
    assert mitigation["should_mitigate"] is True
    assert mitigation.get("alert_dispatched") is True
    assert "alert_id" in mitigation


def test_alert_notification_dispatcher():
    """Test 3: AlertNotificationDispatcher email payload formatting and history."""
    dispatcher = AlertNotificationDispatcher()
    mitigation_res = {
        "recommended_action": "RETRAIN_MODEL",
        "expected_cost_miss": 15000.0,
        "net_economic_benefit": 12500.0,
        "reasoning": "High PDRI with significant SHAP Explanation Drift."
    }

    record = dispatcher.dispatch_mitigation_alert(
        domain="Fraud",
        pdri_score=0.82,
        eds_score=0.68,
        mitigation_res=mitigation_res
    )

    assert record["status"] in ["SENT", "SIMULATED"]
    assert record["domain"] == "Fraud"
    assert "[DRIFTGUARD ALERT]" in record["subject"]
    assert len(dispatcher.get_alert_history()) == 1


def test_db_persistence_fallback():
    """Test 4: Database session initialization and telemetry record persistence."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        rec = DomainDatasetRecord(
            domain="TestDomain",
            baseline_sample_count=1000,
            drifted_sample_count=1000,
            drift_detected=True,
            num_drifting_features=2,
            mean_ks=0.25,
            mean_psi=0.35,
            mmd=0.15,
            wasserstein=0.45
        )
        db.add(rec)

        sla_rec = SlaViolationRecord(
            domain="TestDomain",
            total_latency_ms=250.0,
            pdri_latency_ms=20.0,
            eds_latency_ms=220.0,
            stream_ingest_ms=10.0
        )
        db.add(sla_rec)

        calib_rec = PdriCalibrationRecord(
            domain="TestDomain",
            weights_json=[0.125] * 8,
            calibration_mode="Test Calibration"
        )
        db.add(calib_rec)

        db.commit()
        db.refresh(rec)
        db.refresh(sla_rec)
        db.refresh(calib_rec)

        assert rec.id is not None
        assert sla_rec.id is not None
        assert calib_rec.id is not None
    finally:
        db.close()
