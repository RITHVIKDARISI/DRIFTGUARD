"""
SQLAlchemy ORM Table Models for DriftGuard v2.0 PostgreSQL Database.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text, JSON
from driftguard.db.database import Base

class DomainDatasetRecord(Base):
    """Stores dataset baseline & drifted sample metadata per domain."""
    __tablename__ = "domain_datasets"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True) # Finance, Fraud, Healthcare, Transportation
    baseline_sample_count = Column(Integer, default=3000)
    drifted_sample_count = Column(Integer, default=3000)
    drift_detected = Column(Boolean, default=False)
    num_drifting_features = Column(Integer, default=0)
    mean_ks = Column(Float, default=0.0)
    mean_psi = Column(Float, default=0.0)
    mmd = Column(Float, default=0.0)
    wasserstein = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)

class DriftEventRecord(Base):
    """Audit log of real-time stream drift detections."""
    __tablename__ = "drift_events"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True)
    batch_size = Column(Integer, default=100)
    drift_severity = Column(Float, default=0.0)
    events_processed = Column(Integer, default=0)
    pdri_score = Column(Float, default=0.0)
    risk_band = Column(String(20), default="LOW") # LOW, MEDIUM, HIGH
    forecasted_drift_prob = Column(Float, default=0.0)
    timestamp = Column(DateTime, default=datetime.utcnow)

class PdriCalibrationRecord(Base):
    """Audit log of 8-factor sub-signal weight calibration."""
    __tablename__ = "pdri_calibration_logs"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True)
    model_version = Column(String(50), default="v2.0.4-prod")
    weights_json = Column(JSON, nullable=False) # List of 8 floats summing to 1.0
    calibration_mode = Column(String(100), default="Asynchronous Feedback")
    created_at = Column(DateTime, default=datetime.utcnow)

class EconomicMitigationRecord(Base):
    """Audit log of cost-aware mitigation triggers."""
    __tablename__ = "economic_mitigations"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True)
    cost_miss = Column(Float, default=25000.0)
    cost_alert = Column(Float, default=2500.0)
    should_mitigate = Column(Boolean, default=False)
    net_economic_benefit = Column(Float, default=0.0)
    reasoning = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class SlaViolationRecord(Base):
    """Audit log of SLA latency violations (total latency > 200ms)."""
    __tablename__ = "sla_violations"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String(50), nullable=False, index=True)
    total_latency_ms = Column(Float, nullable=False)
    pdri_latency_ms = Column(Float, nullable=False)
    eds_latency_ms = Column(Float, nullable=False)
    stream_ingest_ms = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
