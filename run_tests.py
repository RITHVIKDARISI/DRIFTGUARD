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
from tests.test_scientific_integrity import test_no_hardcoded_scientific_metrics_in_codebase, test_evaluator_produces_dynamic_types_and_bounds
from tests.test_experiment_mode import test_experiment_manifest_generation, test_paper_mode_enforces_dataset_existence
from tests.test_forecasting_targets import test_task_a_drift_severity_computation, test_task_b_degradation_label_construction, test_degradation_risk_forecasters_bounds
from tests.test_calibrated_pdri import test_legacy_heuristic_pdri, test_calibrated_pdri_fitting_and_ece
from tests.test_economic_model import test_decision_theoretic_action_selection, test_trajectory_economic_metrics, test_cost_sensitivity_curve
from tests.test_streaming_baselines import test_adwin_detector_on_mean_shift, test_kswin_detector_on_distribution_shift, test_page_hinkley_detector, test_ddm_detector_on_error_surge
from tests.test_tool_adapters import test_tool_adapters_availability_and_metadata
from tests.test_controlled_drift_generator import test_12_drift_patterns
from tests.test_dataset_registry import test_registry_metadata_and_temporal_splits
from tests.test_rq_experiments import test_rq1_runner, test_rq2_runner, test_rq3_runner, test_rq4_runner, test_ablation_runner
from tests.test_statistical_evaluator import test_bootstrap_ci, test_paired_wilcoxon_and_holm_bonferroni
from tests.test_multiview_fusion import test_multiview_gated_fusion_torch, test_multiview_forecaster_fit_and_attribution
from experiments.runners.multiview_fusion_runner import run_multiview_fusion_experiment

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

    print("\nRunning Scientific Architecture & Integrity Verification (Prompts 1-7)...")
    test_no_hardcoded_scientific_metrics_in_codebase()
    print("[PASS] test_no_hardcoded_scientific_metrics_in_codebase (Prompt 1 Integrity Guard) PASSED")

    test_evaluator_produces_dynamic_types_and_bounds()
    print("[PASS] test_evaluator_produces_dynamic_types_and_bounds (Prompt 1 Dynamic Evaluator) PASSED")

    test_experiment_manifest_generation()
    test_paper_mode_enforces_dataset_existence()
    print("[PASS] test_experiment_mode (Prompt 2 Demo vs Paper Separation) PASSED")

    test_task_a_drift_severity_computation()
    test_task_b_degradation_label_construction()
    test_degradation_risk_forecasters_bounds()
    print("[PASS] test_forecasting_targets (Prompt 3 Task A & Task B Forecasters) PASSED")

    test_legacy_heuristic_pdri()
    test_calibrated_pdri_fitting_and_ece()
    print("[PASS] test_calibrated_pdri (Prompt 4 CalibratedPDRI & ECE) PASSED")

    test_decision_theoretic_action_selection()
    test_trajectory_economic_metrics()
    test_cost_sensitivity_curve()
    print("[PASS] test_economic_model (Prompt 5 Decision-Theoretic Cost Policy) PASSED")

    test_adwin_detector_on_mean_shift()
    test_kswin_detector_on_distribution_shift()
    test_page_hinkley_detector()
    test_ddm_detector_on_error_surge()
    print("[PASS] test_streaming_baselines (Prompt 6 Real ADWIN/KSWIN/DDM Detectors) PASSED")

    test_tool_adapters_availability_and_metadata()
    print("[PASS] test_tool_adapters (Prompt 7 Real Tool Adapters) PASSED")

    print("\nRunning Controlled Experiments & Statistical Evaluation (Prompts 8-15)...")
    test_12_drift_patterns()
    print("[PASS] test_12_drift_patterns (Prompt 8 Controlled 12-Drift Generator) PASSED")

    test_registry_metadata_and_temporal_splits()
    print("[PASS] test_registry_metadata_and_temporal_splits (Prompt 9 Real Dataset Registry) PASSED")

    test_rq1_runner()
    test_rq2_runner()
    test_rq3_runner()
    test_rq4_runner()
    test_ablation_runner()
    print("[PASS] test_rq_experiments (Prompts 10-14 RQ1-RQ4 & 10-Way Ablation Runners) PASSED")

    test_bootstrap_ci()
    test_paired_wilcoxon_and_holm_bonferroni()
    print("[PASS] test_statistical_evaluator (Prompt 15 Bootstrap CIs & Holm-Bonferroni) PASSED")

    print("\nRunning Q1 Methodological Upgrade (Prompt 29 Multi-View Gated Fusion)...")
    test_multiview_gated_fusion_torch()
    test_multiview_forecaster_fit_and_attribution()
    print("[PASS] test_multiview_fusion (Prompt 29 Learned Gated Multi-View Fusion) PASSED")

    print("\nRunning Dynamic Scientific RQ1-RQ4 Benchmark Suite Verification...")
    test_scientific_benchmarks_rq1_rq4()
    print("[PASS] test_scientific_benchmarks_rq1_rq4 PASSED")

    print("\nALL 36 DRIFTGUARD UNIT, ARCHITECTURE, MULTI-VIEW & STATISTICAL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
