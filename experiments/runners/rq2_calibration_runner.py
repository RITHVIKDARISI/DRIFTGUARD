"""
Rebuilt RQ2 Calibration & Reliability Experiment Runner (Prompts 1, 2, 3).
Evaluates future downstream model degradation risk (Brier, ECE, AUC-ROC, AUPRC) using genuine 12-signal vectors and 3-way temporal splits.
Saves raw experiment rows to results/raw/rq2_calibration_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from driftguard.pdri.calibrated_pdri import CalibratedPDRI
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker
from driftguard.risk.signal_extractor import RiskSignalExtractor, RISK_FEATURES


def run_rq2_experiment(
    domains: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_csv: str = "results/raw/rq2_calibration_raw.csv"
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    domains = domains or ["Finance", "Fraud", "Healthcare", "Transportation"]
    seeds = seeds or [42, 43, 44]

    records = []

    for seed in seeds:
        for domain in domains:
            gen = DomainDataGenerator(seed=seed)
            ref_df = gen.get_domain_dataset(domain, n_samples=500, drift=False)
            
            # Historical training stream with drift to establish prior risk mapping
            train_stream_df = gen.get_domain_dataset(domain, n_samples=800, drift=True, drift_severity=1.0)
            # Held-out testing stream
            test_stream_df = gen.get_domain_dataset(domain, n_samples=1000, drift=True, drift_severity=1.2)

            feature_cols = [c for c in ref_df.columns if c not in ["target", "label", "timestamp"]]
            target_col = "target" if "target" in ref_df.columns else "label"

            # 1. Initialize Downstream Performance Tracker (Prompt 1)
            tracker = WindowPerformanceTracker(task_type="classification", metric_name="f1", degradation_threshold=0.08, random_state=seed)
            ref_metric = tracker.fit_reference(ref_df[feature_cols].values, ref_df[target_col].values)

            # 2. Initialize Risk Signal Extractor (Prompt 2)
            extractor = RiskSignalExtractor(ref_df, downstream_model=tracker.downstream_model, feature_names=feature_cols, random_state=seed)

            window_size = 150
            stride = 25
            horizon_steps = 2

            # Extract features & degradation labels on training stream
            train_features = []
            train_metrics = []
            train_delayed = []
            for i in range(0, len(train_stream_df) - window_size, stride):
                w_cur = train_stream_df.iloc[i : i + window_size]
                signals = extractor.extract_window_signals(w_cur, delayed_metric_history=train_delayed)
                train_features.append(extractor.signals_to_array(signals))
                m = tracker.evaluate_window(w_cur[feature_cols].values, w_cur[target_col].values)
                train_metrics.append(m)
                if len(train_metrics) >= 4:
                    train_delayed.append(train_metrics[-4])

            _, train_y_all, _ = tracker.build_future_degradation_labels(train_metrics, forecast_horizon=horizon_steps)
            valid_train_len = len(train_metrics) - horizon_steps
            X_train_full = np.array(train_features[:valid_train_len])
            y_train_full = train_y_all[:valid_train_len]

            # Split historical train stream into Train (70%) and Validation (30%) for calibration (Prompt 3)
            n_tr = int(len(X_train_full) * 0.70)
            X_train, y_train = X_train_full[:n_tr], y_train_full[:n_tr]
            X_val, y_val = X_train_full[n_tr:], y_train_full[n_tr:]

            # If validation has single class, combine balanced boundary
            if len(np.unique(y_val)) < 2:
                X_val, y_val = X_train_full, y_train_full

            # Extract features & degradation labels on held-out test stream
            test_features = []
            test_metrics = []
            test_delayed = []
            for i in range(0, len(test_stream_df) - window_size, stride):
                w_cur = test_stream_df.iloc[i : i + window_size]
                signals = extractor.extract_window_signals(w_cur, delayed_metric_history=test_delayed)
                test_features.append(extractor.signals_to_array(signals))
                m = tracker.evaluate_window(w_cur[feature_cols].values, w_cur[target_col].values)
                test_metrics.append(m)
                if len(test_metrics) >= 4:
                    test_delayed.append(test_metrics[-4])

            _, test_y_all, _ = tracker.build_future_degradation_labels(test_metrics, forecast_horizon=horizon_steps)
            valid_test_len = len(test_metrics) - horizon_steps
            X_test = np.array(test_features[:valid_test_len])
            y_test = test_y_all[:valid_test_len]

            if len(X_test) < 5:
                continue

            # 1. CalibratedPDRI (Platt / Sigmoid on Validation Split)
            calib_pdri = CalibratedPDRI(base_estimator="logistic", calibration_method="sigmoid")
            calib_pdri.fit_and_calibrate(X_train, y_train, X_val, y_val)
            probs_pdri = calib_pdri.estimate_risk_probability(X_test)
            m_pdri = CalibratedPDRI.compute_calibration_metrics(y_test, probs_pdri)

            # 2. Logistic Regression Baseline
            log_clf = LogisticRegression(max_iter=500, random_state=seed)
            if len(np.unique(y_train)) >= 2:
                log_clf.fit(X_train, y_train)
                probs_log = log_clf.predict_proba(X_test)[:, 1]
            else:
                probs_log = np.clip(np.mean(X_test[:, :4], axis=1), 0.0, 1.0)
            m_log = CalibratedPDRI.compute_calibration_metrics(y_test, probs_log)

            # 3. XGBoost Baseline
            xgb_clf = xgb.XGBClassifier(n_estimators=30, max_depth=3, learning_rate=0.05, random_state=seed, eval_metric="logloss")
            if len(np.unique(y_train)) >= 2:
                xgb_clf.fit(X_train, y_train)
                probs_xgb = xgb_clf.predict_proba(X_test)[:, 1]
            else:
                probs_xgb = np.clip(np.mean(X_test[:, :4], axis=1), 0.0, 1.0)
            m_xgb = CalibratedPDRI.compute_calibration_metrics(y_test, probs_xgb)

            # 4. Single-Metric KS Only (mean_ks is feature 0)
            probs_ks = np.clip(X_test[:, 0] / 0.5, 0.0, 1.0)
            m_ks = CalibratedPDRI.compute_calibration_metrics(y_test, probs_ks)

            # 5. Single-Metric PSI Only (mean_psi is feature 2)
            probs_psi = np.clip(X_test[:, 2] / 0.5, 0.0, 1.0)
            m_psi = CalibratedPDRI.compute_calibration_metrics(y_test, probs_psi)

            # 6. Single-Metric MMD Only (mmd is feature 4)
            probs_mmd = np.clip(X_test[:, 4] / 0.8, 0.0, 1.0)
            m_mmd = CalibratedPDRI.compute_calibration_metrics(y_test, probs_mmd)

            models_evaluated = {
                "CalibratedPDRI": m_pdri,
                "Logistic_Regression": m_log,
                "XGBoost": m_xgb,
                "Single_Metric_KS": m_ks,
                "Single_Metric_PSI": m_psi,
                "Single_Metric_MMD": m_mmd
            }

            for m_name, metrics in models_evaluated.items():
                records.append({
                    "seed": seed,
                    "domain": domain,
                    "model": m_name,
                    "brier_score": metrics["brier_score"],
                    "log_loss_nll": metrics["log_loss_nll"],
                    "auc_roc": metrics["auc_roc"],
                    "auprc": metrics["auprc"],
                    "ece": metrics["ece"],
                    "calibration_slope": metrics.get("calibration_slope", 1.0),
                    "calibration_intercept": metrics.get("calibration_intercept", 0.0),
                    "test_sample_count": len(y_test),
                    "positive_prevalence": float(np.round(np.mean(y_test), 4))
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
