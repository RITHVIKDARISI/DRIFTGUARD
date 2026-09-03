"""
True RQ1 Detection Experiment Runner.
Evaluates detection delay vs False Positive Rate (FPR), precision, recall, and lead time across detectors.
Saves raw experiment rows to results/raw/rq1_detection_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import time
import numpy as np
import pandas as pd

from driftguard.benchmark.controlled_drift_generator import ControlledDriftGenerator
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.forecasting.targets import DegradationRiskForecaster
from driftguard.benchmark.streaming_baselines import RealADWINDetector, RealKSWINDetector, RealDDMDetector
from driftguard.benchmark.classical_baselines import KSOnlyBaseline, PSIOnlyBaseline


def run_rq1_experiment(
    drift_types: Optional[List[str]] = None,
    severities: Optional[List[float]] = None,
    seeds: Optional[List[int]] = None,
    output_csv: str = "results/raw/rq1_detection_raw.csv"
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    drift_types = drift_types or ["gradual", "abrupt", "covariate", "concept"]
    severities = severities or [0.5, 1.0, 1.5]
    seeds = seeds or [42, 43, 44]

    records = []

    for seed in seeds:
        gen = ControlledDriftGenerator(seed=seed)
        ref_df = gen.generate_base_data(n_samples=500)

        for d_type in drift_types:
            for sev in severities:
                start_idx = 400
                end_idx = 800
                stream_df, meta = gen.generate_stream(
                    drift_type=d_type,
                    n_samples=1000,
                    start_index=start_idx,
                    end_index=end_idx,
                    severity=sev
                )

                # Initialize Detectors
                detectors = {
                    "DriftGuard_Forecaster": DegradationRiskForecaster(model_type="xgboost"),
                    "ADWIN": RealADWINDetector(delta=0.005),
                    "KSWIN": RealKSWINDetector(alpha=0.01),
                    "KS_Only": KSOnlyBaseline(),
                    "PSI_Only": PSIOnlyBaseline()
                }

                # Pretrain forecaster on reference data with synthetic pre-training
                X_pre = np.random.uniform(0, 0.4, size=(30, 5, 4))
                y_pre = (X_pre[:, -1, 0] > 0.25).astype(int)
                detectors["DriftGuard_Forecaster"].fit(X_pre, y_pre)

                drift_engine = MultiMetricDriftEngine()
                window_size = 150
                stride = 15
                drift_history = []

                first_alerts = {k: None for k in detectors}
                false_positives = {k: 0 for k in detectors}
                true_positives = {k: 0 for k in detectors}

                for step_i in range(0, len(stream_df) - window_size, stride):
                    cur_w = stream_df.iloc[step_i : step_i + window_size]
                    cur_end_idx = step_i + window_size
                    is_in_drift_region = (cur_end_idx >= start_idx)

                    # Compute drift vector
                    vec = drift_engine.compute_drift_vector(ref_df, cur_w)
                    drift_history.append([vec["mean_ks"], vec["mean_psi"], vec["mmd"], vec["wasserstein"]])

                    # 1. DriftGuard Forecaster
                    seq_len = 5
                    if len(drift_history) < seq_len:
                        X_seq = np.array([[drift_history[0]] * (seq_len - len(drift_history)) + drift_history])
                    else:
                        X_seq = np.array([drift_history[-seq_len:]])
                    dg_prob = detectors["DriftGuard_Forecaster"].predict_proba(X_seq)[0]
                    if dg_prob > 0.40:
                        if is_in_drift_region:
                            true_positives["DriftGuard_Forecaster"] += 1
                            if first_alerts["DriftGuard_Forecaster"] is None:
                                first_alerts["DriftGuard_Forecaster"] = cur_end_idx
                        else:
                            false_positives["DriftGuard_Forecaster"] += 1

                    # 2. ADWIN
                    val_to_stream = vec["mean_ks"]
                    if detectors["ADWIN"].update(val_to_stream):
                        if is_in_drift_region:
                            true_positives["ADWIN"] += 1
                            if first_alerts["ADWIN"] is None:
                                first_alerts["ADWIN"] = cur_end_idx
                        else:
                            false_positives["ADWIN"] += 1

                    # 3. KSWIN
                    if detectors["KSWIN"].update(val_to_stream):
                        if is_in_drift_region:
                            true_positives["KSWIN"] += 1
                            if first_alerts["KSWIN"] is None:
                                first_alerts["KSWIN"] = cur_end_idx
                        else:
                            false_positives["KSWIN"] += 1

                    # 4. KS Only
                    if detectors["KS_Only"].detect(ref_df, cur_w):
                        if is_in_drift_region:
                            true_positives["KS_Only"] += 1
                            if first_alerts["KS_Only"] is None:
                                first_alerts["KS_Only"] = cur_end_idx
                        else:
                            false_positives["KS_Only"] += 1

                    # 5. PSI Only
                    if detectors["PSI_Only"].detect(ref_df, cur_w):
                        if is_in_drift_region:
                            true_positives["PSI_Only"] += 1
                            if first_alerts["PSI_Only"] is None:
                                first_alerts["PSI_Only"] = cur_end_idx
                        else:
                            false_positives["PSI_Only"] += 1

                # Record results for each detector
                for d_name in detectors:
                    alert_step = first_alerts[d_name]
                    delay = max(0, alert_step - start_idx) if alert_step is not None else (len(stream_df) - start_idx)
                    detected = (alert_step is not None)
                    fp = false_positives[d_name]
                    tp = true_positives[d_name]
                    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if detected else 0.0)
                    recall = 1.0 if detected else 0.0

                    records.append({
                        "seed": seed,
                        "drift_type": d_type,
                        "severity": sev,
                        "detector": d_name,
                        "detected": detected,
                        "first_alert_step": alert_step,
                        "detection_delay": int(delay),
                        "false_positives": fp,
                        "precision": float(np.round(precision, 4)),
                        "recall": float(np.round(recall, 4))
                    })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
