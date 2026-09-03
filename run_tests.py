"""
Direct Test Runner for DriftGuard (UTF-8 / CP1252 safe).
"""

import sys
import io

# Force stdout encoding to utf-8 if possible
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from tests.test_drift_engine import test_ks_and_psi_detection, test_multi_metric_drift_engine
from tests.test_pdri_and_components import (
    test_drift_forecaster,
    test_pdri_calculator,
    test_weight_calibrator,
    test_cost_aware_mitigation,
    test_drift_forecaster_tcn_and_lstm_sequence,
    test_alert_cooldown,
    test_feedback_loop_recalibration_cadence,
    test_window_stride_emission
)
from tests.test_architecture_pipeline import test_kafka_spark_connector_ingestion, test_full_system_architecture_pipeline, test_alert_notification_dispatcher, test_db_persistence_fallback
from tests.test_benchmark_suite import test_scientific_benchmarks_rq1_rq4

def main():
    print("Running DriftGuard Core Verification Suite...")
    
    test_ks_and_psi_detection()
    print("[PASS] test_ks_and_psi_detection PASSED")

    test_multi_metric_drift_engine()
    print("[PASS] test_multi_metric_drift_engine PASSED")

    test_drift_forecaster()
    print("[PASS] test_drift_forecaster PASSED")

    test_drift_forecaster_tcn_and_lstm_sequence()
    print("[PASS] test_drift_forecaster_tcn_and_lstm_sequence PASSED")

    test_pdri_calculator()
    print("[PASS] test_pdri_calculator PASSED")

    test_weight_calibrator()
    print("[PASS] test_weight_calibrator PASSED")

    test_cost_aware_mitigation()
    print("[PASS] test_cost_aware_mitigation PASSED")

    test_alert_cooldown()
    print("[PASS] test_alert_cooldown PASSED")

    test_feedback_loop_recalibration_cadence()
    print("[PASS] test_feedback_loop_recalibration_cadence PASSED")

    test_window_stride_emission()
    print("[PASS] test_window_stride_emission PASSED")

    test_kafka_spark_connector_ingestion()
    print("[PASS] test_kafka_spark_connector_ingestion PASSED")

    test_full_system_architecture_pipeline()
    print("[PASS] test_full_system_architecture_pipeline PASSED")

    test_alert_notification_dispatcher()
    print("[PASS] test_alert_notification_dispatcher PASSED")

    test_db_persistence_fallback()
    print("[PASS] test_db_persistence_fallback PASSED")

    print("\nRunning Scientific RQ1-RQ4 Benchmark Suite Verification...")
    test_scientific_benchmarks_rq1_rq4()
    print("[PASS] test_scientific_benchmarks_rq1_rq4 PASSED")

    print("\nALL CORE DRIFTGUARD UNIT, ARCHITECTURE & SCIENTIFIC BENCHMARK TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
