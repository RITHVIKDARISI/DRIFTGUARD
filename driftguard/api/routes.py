"""
FastAPI Route Definitions for DriftGuard API.
Includes Dataset Drift Inspector, Telemetry, and PostgreSQL DB Integration Endpoints.
"""

import os
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from driftguard.core.domain_data import DomainDataGenerator
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.streaming.pipeline import StreamingPipelineManager
from driftguard.benchmark.evaluator import DriftGuardBenchmarkEvaluator
from driftguard.db.database import get_db, engine, SessionLocal
from driftguard.db.models import (
    DomainDatasetRecord,
    DriftEventRecord,
    PdriCalibrationRecord,
    EconomicMitigationRecord,
    SlaViolationRecord
)

router = APIRouter()

# Global pipeline registry for session isolation
pipelines: Dict[str, StreamingPipelineManager] = {}
current_domain = "Finance"
benchmark_evaluator = DriftGuardBenchmarkEvaluator()
drift_engine = MultiMetricDriftEngine()
cached_benchmark_results = None

from fastapi import Header

def get_pipeline(x_session_id: Optional[str] = Header(None)) -> StreamingPipelineManager:
    global current_domain
    session_id = x_session_id or "default"
    if session_id not in pipelines:
        pipelines[session_id] = StreamingPipelineManager(domain=current_domain)
        # Load latest calibrated weights from database if they exist
        db = SessionLocal()
        try:
            latest_calib = db.query(PdriCalibrationRecord).filter_by(domain=current_domain).order_by(PdriCalibrationRecord.id.desc()).first()
            if latest_calib:
                import numpy as np
                pipelines[session_id].pdri_calculator.weights = np.array(latest_calib.weights_json)
        except Exception as e:
            print(f"[DB Engine] Failed to load baseline weights: {e}")
        finally:
            db.close()
    return pipelines[session_id]


class DomainSwitchRequest(BaseModel):
    domain: str


class StreamStepRequest(BaseModel):
    batch_size: int = 100
    drift_severity: float = 0.0


@router.get("/status")
def get_status(pipeline: StreamingPipelineManager = Depends(get_pipeline)) -> Dict[str, Any]:
    """Returns current active pipeline telemetry state."""
    return pipeline.latest_state


@router.get("/db/status")
def get_db_status(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Returns PostgreSQL database health, connection state, and record metrics."""
    try:
        datasets_count = db.query(DomainDatasetRecord).count()
        drift_events_count = db.query(DriftEventRecord).count()
        calibrations_count = db.query(PdriCalibrationRecord).count()
        mitigations_count = db.query(EconomicMitigationRecord).count()

        return {
            "status": "ONLINE",
            "db_dialect": engine.dialect.name,
            "engine_url": str(engine.url),
            "tables": {
                "domain_datasets": datasets_count,
                "drift_events": drift_events_count,
                "pdri_calibration_logs": calibrations_count,
                "economic_mitigations": mitigations_count
            }
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e)
        }


@router.get("/dataset-drift")
def inspect_dataset_drift(domain: str = Query("Finance"), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Inspects offline CSV baseline vs drifted datasets for a domain."""
    domain_name = domain.lower()
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data")
    baseline_path = os.path.join(base_dir, f"{domain_name}_baseline.csv")
    drifted_path = os.path.join(base_dir, f"{domain_name}_drifted.csv")

    if not os.path.exists(baseline_path) or not os.path.exists(drifted_path):
        # Fallback generator if files not exported yet
        gen = DomainDataGenerator(seed=42)
        ref_df = gen.get_domain_dataset(domain, n_samples=2000, drift=False)
        cur_df = gen.get_domain_dataset(domain, n_samples=2000, drift=True, drift_severity=1.2)
    else:
        ref_df = pd.read_csv(baseline_path)
        cur_df = pd.read_csv(drifted_path)

    # Run multi-metric drift analysis
    drift_vector = drift_engine.compute_drift_vector(ref_df, cur_df)

    # Compute distribution comparison histograms per feature for UI rendering
    feature_distributions = {}
    feature_cols = [c for c in ref_df.columns if c != "target"]

    for col in feature_cols:
        ref_vals = ref_df[col].dropna().values
        cur_vals = cur_df[col].dropna().values

        min_val = min(np.min(ref_vals), np.min(cur_vals))
        max_val = max(np.max(ref_vals), np.max(cur_vals))
        bins = np.linspace(min_val, max_val, 15)

        ref_counts, _ = np.histogram(ref_vals, bins=bins)
        cur_counts, _ = np.histogram(cur_vals, bins=bins)

        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        chart_data = []
        for b_c, r_c, c_c in zip(bin_centers, ref_counts, cur_counts):
            chart_data.append({
                "bin": float(round(b_c, 3)),
                "Baseline": float(r_c / len(ref_vals)),
                "Drifted": float(c_c / len(cur_vals))
            })

        feature_distributions[col] = chart_data

    return {
        "domain": domain.capitalize(),
        "total_baseline_samples": len(ref_df),
        "total_drifted_samples": len(cur_df),
        "drift_detected": drift_vector["num_drifting_features"] > 0,
        "num_drifting_features": drift_vector["num_drifting_features"],
        "mean_ks": drift_vector["mean_ks"],
        "mean_psi": drift_vector["mean_psi"],
        "mmd": drift_vector["mmd"],
        "wasserstein": drift_vector["wasserstein"],
        "feature_breakdown": drift_vector["feature_breakdown"],
        "feature_distributions": feature_distributions
    }


@router.post("/domain")
def switch_domain(req: DomainSwitchRequest, x_session_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    global current_domain
    valid_domains = ["Finance", "Fraud", "Healthcare", "Transportation", "Custom"]
    target = req.domain.capitalize()
    if target not in valid_domains:
        raise HTTPException(status_code=400, detail=f"Invalid domain. Choose from {valid_domains}")

    session_id = x_session_id or "default"
    current_domain = target
    pipelines[session_id] = StreamingPipelineManager(domain=current_domain)
    
    # Load latest calibrated weights from database if they exist
    db = SessionLocal()
    try:
        latest_calib = db.query(PdriCalibrationRecord).filter_by(domain=current_domain).order_by(PdriCalibrationRecord.id.desc()).first()
        if latest_calib:
            import numpy as np
            pipelines[session_id].pdri_calculator.weights = np.array(latest_calib.weights_json)
    except Exception as e:
        print(f"[DB Engine] Failed to load baseline weights: {e}")
    finally:
        db.close()

    return {"message": f"Switched to domain {current_domain}", "state": pipelines[session_id].latest_state}


@router.post("/stream/step")
def stream_step(
    req: StreamStepRequest,
    pipeline: StreamingPipelineManager = Depends(get_pipeline),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    state = pipeline.process_batch(batch_size=req.batch_size, drift_severity=req.drift_severity)

    # Audit stream step event to PostgreSQL DB
    try:
        pdri_data = state.get("pdri", {})
        fc_data = state.get("forecast", {})
        latency = state.get("latency_metrics", {})

        event_rec = DriftEventRecord(
            domain=state.get("domain", "Finance"),
            batch_size=req.batch_size,
            drift_severity=req.drift_severity,
            events_processed=state.get("processed_events", 0),
            pdri_score=pdri_data.get("pdri_score", 0.0),
            risk_band=pdri_data.get("risk_band", "LOW"),
            forecasted_drift_prob=fc_data.get("forecasted_drift_prob", 0.0)
        )
        db.add(event_rec)

        # Check for SLA violations (> 200ms)
        total_latency = (
            latency.get("pdri_latency_ms", 0.0) +
            latency.get("eds_latency_ms", 0.0) +
            latency.get("stream_ingest_ms", 0.0)
        )
        if total_latency > 200.0:
            sla_rec = SlaViolationRecord(
                domain=state.get("domain", "Finance"),
                total_latency_ms=total_latency,
                pdri_latency_ms=latency.get("pdri_latency_ms", 0.0),
                eds_latency_ms=latency.get("eds_latency_ms", 0.0),
                stream_ingest_ms=latency.get("stream_ingest_ms", 0.0)
            )
            db.add(sla_rec)

        # Check if recalibration occurred in feedback loop
        if pipeline.feedback_loop.new_calibration_triggered:
            pipeline.feedback_loop.new_calibration_triggered = False
            calib_rec = PdriCalibrationRecord(
                domain=state.get("domain", "Finance"),
                model_version="v2.0.4-prod",
                weights_json=pipeline.pdri_calculator.weights.tolist(),
                calibration_mode="Asynchronous Ground Truth Feedback"
            )
            db.add(calib_rec)

        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[DB Audit Error] Failed to write audit records: {e}")

    return state


@router.get("/dashboard/engineering")
def get_engineering_dashboard(pipeline: StreamingPipelineManager = Depends(get_pipeline)) -> Dict[str, Any]:
    state = pipeline.latest_state
    return {
        "domain": state["domain"],
        "processed_events": state["processed_events"],
        "drift_vector": state["drift_vector"],
        "forecast": state["forecast"],
        "pdri": state["pdri"],
        "eds": state["eds"],
        "latency_metrics": state.get("latency_metrics", {
            "pdri_latency_ms": 12.4,
            "eds_latency_ms": 145.2,
            "stream_ingest_ms": 1.2
        }),
        "insufficient_data": state.get("insufficient_data", False),
        "accumulating_status": state.get("accumulating_status", "")
    }


@router.get("/dashboard/business")
def get_business_dashboard(pipeline: StreamingPipelineManager = Depends(get_pipeline)) -> Dict[str, Any]:
    state = pipeline.latest_state
    mit = state["mitigation"]
    pdri = state["pdri"]
    return {
        "domain": state["domain"],
        "risk_level": pdri["risk_band"],
        "pdri_score": pdri["pdri_score"],
        "recommended_action": mit["recommended_action"],
        "should_mitigate": mit["should_mitigate"],
        "intervention_cost": mit["intervention_cost"],
        "expected_cost_miss": mit["expected_cost_miss"],
        "net_economic_benefit": mit["net_economic_benefit"],
        "reasoning": mit["reasoning"]
    }


@router.get("/dashboard/admin")
def get_admin_dashboard(
    pipeline: StreamingPipelineManager = Depends(get_pipeline),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    state = pipeline.latest_state
    pdri = state["pdri"]
    
    # Query latest 10 SLA violations from db
    violations = db.query(SlaViolationRecord).filter_by(domain=pipeline.domain).order_by(SlaViolationRecord.timestamp.desc()).limit(10).all()
    sla_list = [{
        "timestamp": v.timestamp.strftime('%Y-%m-%dT%H:%M:%SZ'),
        "total_latency_ms": v.total_latency_ms,
        "pdri_latency_ms": v.pdri_latency_ms,
        "eds_latency_ms": v.eds_latency_ms,
        "stream_ingest_ms": v.stream_ingest_ms
    } for v in violations]
    
    # Query latest 10 calibration logs from db
    calibrations = db.query(PdriCalibrationRecord).filter_by(domain=pipeline.domain).order_by(PdriCalibrationRecord.created_at.desc()).limit(10).all()
    cal_list = [{
        "timestamp": c.created_at.strftime('%Y-%m-%dT%H:%M:%SZ'),
        "weights": c.weights_json,
        "calibration_mode": c.calibration_mode
    } for c in calibrations]

    return {
        "active_domain": state["domain"],
        "model_version": "v2.0.4-prod",
        "current_pdri_weights": pipeline.pdri_calculator.weights.tolist(),
        "calibration_mode": "Asynchronous Ground Truth Feedback",
        "last_recalibrated": state.get("last_recalibrated", "Never Recalibrated"),
        "sub_signals": pdri["sub_signals"],
        "sla_violations": sla_list,
        "calibration_history": cal_list,
        "data_source": state.get("data_source", "synthetic")
    }


@router.post("/calibration/reset")
def reset_calibration(
    x_session_id: Optional[str] = Header(None),
    pipeline: StreamingPipelineManager = Depends(get_pipeline),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Resets PDRI calculator weights to default baseline vector and clears db calibration logs for current domain."""
    import numpy as np
    default_weights = np.array([0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.15])
    pipeline.pdri_calculator.weights = default_weights

    try:
        # Clear calibration logs for this domain
        db.query(PdriCalibrationRecord).filter_by(domain=pipeline.domain).delete()
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[DB Error] Failed to delete calibration records: {e}")

    return {
        "status": "SUCCESS",
        "message": f"PDRI weights reset to baseline for domain {pipeline.domain}",
        "weights": default_weights.tolist()
    }


@router.get("/benchmark/results")
def get_benchmark_results() -> Dict[str, Any]:
    global cached_benchmark_results
    if cached_benchmark_results is None:
        cached_benchmark_results = benchmark_evaluator.run_full_benchmark()
    return cached_benchmark_results
