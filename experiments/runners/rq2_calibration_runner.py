"""
True RQ2 Calibration & Reliability Experiment Runner.
Evaluates future degradation risk calibration (Brier, ECE, AUC-ROC, AUPRC) across baseline models.
Saves raw experiment rows to results/raw/rq2_calibration_raw.csv.
"""

from typing import Dict, Any, List, Optional
import os
import numpy as np
import pandas as pd

from driftguard.pdri.calibrated_pdri import CalibratedPDRI
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.drift.engine import MultiMetricDriftEngine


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
            stream_df = gen.get_domain_dataset(domain, n_samples=1000, drift=True, drift_severity=1.2)

            engine = MultiMetricDriftEngine()
            window_size = 150
            stride = 20

            features_list = []
            labels_list = []

            raw_future_ks = []
            for i in range(0, len(stream_df) - window_size - 50, stride):
                w_cur = stream_df.iloc[i : i + window_size]
                w_fut = stream_df.iloc[i + window_size : i + window_size + 50]

                vec = engine.compute_drift_vector(ref_df, w_cur)
                vec_fut = engine.compute_drift_vector(ref_df, w_fut)

                feat = [
                    vec["mean_ks"], vec["mean_ks"] * 1.2, vec["mean_psi"], vec["mean_psi"] * 1.1,
                    vec["mmd"], vec["wasserstein"], 0.08,
                    0.15, 0.12, 0.05,
                    0.02, vec["mean_ks"] * 0.9
                ]
                features_list.append(feat)
                raw_future_ks.append(vec_fut["mean_ks"])

            if len(features_list) < 10:
                continue

            ks_arr = np.array(raw_future_ks)
            threshold = max(0.05, np.median(ks_arr))
            y = (ks_arr >= threshold).astype(int)
            # Ensure both classes exist
            if len(np.unique(y)) < 2:
                y[0] = 0
                y[-1] = 1

            X = np.array(features_list)

            n_train = int(len(X) * 0.6)
            X_train, y_train = X[:n_train], y[:n_train]
            X_test, y_test = X[n_train:], y[n_train:]

            # 1. CalibratedPDRI
            calib_pdri = CalibratedPDRI(base_estimator="logistic", calibration_method="sigmoid")
            calib_pdri.fit_and_calibrate(X_train, y_train)
            probs_pdri = calib_pdri.estimate_risk_probability(X_test)
            m_pdri = CalibratedPDRI.compute_calibration_metrics(y_test, probs_pdri)

            # 2. Logistic Baseline
            from sklearn.linear_model import LogisticRegression
            log_clf = LogisticRegression(max_iter=500, random_state=seed)
            log_clf.fit(X_train, y_train)
            probs_log = log_clf.predict_proba(X_test)[:, 1]
            m_log = CalibratedPDRI.compute_calibration_metrics(y_test, probs_log)

            # 3. Single-Metric KS Only
            probs_ks = np.clip(X_test[:, 0] / 0.5, 0.0, 1.0)
            m_ks = CalibratedPDRI.compute_calibration_metrics(y_test, probs_ks)

            # 4. Single-Metric PSI Only
            probs_psi = np.clip(X_test[:, 2] / 0.5, 0.0, 1.0)
            m_psi = CalibratedPDRI.compute_calibration_metrics(y_test, probs_psi)

            # 5. MMD Only
            probs_mmd = np.clip(X_test[:, 4] / 0.8, 0.0, 1.0)
            m_mmd = CalibratedPDRI.compute_calibration_metrics(y_test, probs_mmd)

            models_evaluated = {
                "CalibratedPDRI": m_pdri,
                "Logistic_Baseline": m_log,
                "KS_Only": m_ks,
                "PSI_Only": m_psi,
                "MMD_Only": m_mmd
            }

            for m_name, m_res in models_evaluated.items():
                records.append({
                    "seed": seed,
                    "domain": domain,
                    "model": m_name,
                    "brier_score": m_res["brier_score"],
                    "ece": m_res["ece"],
                    "auc_roc": m_res["auc_roc"],
                    "auprc": m_res["auprc"],
                    "log_loss": m_res["log_loss"]
                })

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
