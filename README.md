# DriftGuard: Predictive Multi-View Data Drift Intelligence & Decision-Theoretic Mitigation

[![DriftGuard Scientific CI](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/workflows/ci.yml/badge.svg)](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Research Audit](https://img.shields.io/badge/Research%20Audit-100%25%20PASS-brightgreen.svg)](research_audit/final_readiness.md)

DriftGuard is a research-grade, predictive data drift intelligence and MLOps mitigation framework. It transitions drift monitoring from reactive thresholding to **predictive multi-view risk forecasting** and **decision-theoretic cost minimization**.

---

## 🔬 Core Mathematical Formulation

### 1. Multi-View Predictive Degradation Risk ($R_{t, H}$)
Rather than evaluating drift after degradation occurs, DriftGuard estimates the calibrated probability of future model degradation within horizon $H$:

$$R_{t,H} = P\left(\Delta M_{t+H} > \delta \;\middle|\; Z_t^{\text{stat}}, Z_t^{\text{exp}}, Z_t^{\text{unc}}, \mathcal{H}_t\right)$$

Where:
- $Z_t^{\text{stat}}$: Multi-metric statistical drift vector (KS statistic, Population Stability Index (PSI), Maximum Mean Discrepancy (MMD), Wasserstein distance).
- $Z_t^{\text{exp}}$: Explanation Drift Score (EDS) tracking SHAP feature attribution distribution shifts and rank instability.
- $Z_t^{\text{unc}}$: Model predictive uncertainty (ensemble variance / MC dropout).
- $\mathcal{H}_t$: Historical performance and drift velocity trends.

### 2. Decision-Theoretic Cost Optimization ($a_t^*$)
DriftGuard decouples risk probability estimation from economic decisions, selecting optimal MLOps interventions by minimizing expected loss:

$$a_t^* = \arg\min_{a \in \mathcal{A}} \mathbb{E}\left[C(a, Y_{t+H})\right] = \arg\min_{a \in \mathcal{A}} \left( C_{\text{direct}}(a) + P(\text{residual degradation} \mid a, R_{t,H}) \cdot C_{\text{miss}} \right)$$

Action Space $\mathcal{A}$:
1. `CONTINUE_MONITORING`
2. `INCREASE_FREQUENCY`
3. `SHADOW_DEPLOYMENT`
4. `RETRAIN_MODEL`
5. `ROLLBACK`

---

## 🎯 Research Questions (RQ1–RQ4)

- **RQ1 (Detection Lead Time vs. FPR)**: Does multi-view drift forecasting provide earlier degradation warning than classical reactive detectors (ADWIN, KSWIN, Page-Hinkley, DDM) at comparable false-alarm rates?
- **RQ2 (Probability Calibration & Reliability)**: How well-calibrated is CalibratedPDRI in predicting future degradation events (measured by Brier Score, ECE, AUROC, AUPRC)?
- **RQ3 (Explanation Drift Early Warning)**: Can SHAP explanation shift (EDS) detect concept drift and attribution degradation before statistical distribution tests fire?
- **RQ4 (Economic Policy Savings & Regret)**: Does decision-theoretic mitigation minimize cumulative operational cost and regret relative to an oracle with perfect foresight?

---

## 📁 Repository Structure

```text
DRIFTGUARD/
├── driftguard/                    # Core Python Library
│   ├── drift/                     # Multi-metric drift engine (KS, PSI, MMD, Wasserstein)
│   ├── eds/                       # SHAP Explanation Drift Score (EDS) tracker
│   ├── forecasting/               # Task A (Severity) & Task B (Risk) Forecasters
│   ├── pdri/                      # CalibratedPDRI & LegacyHeuristicPDRI
│   ├── mitigation/                # Decision-Theoretic Cost Model & Alert Dispatcher
│   ├── benchmark/                 # Streaming baselines (ADWIN, KSWIN, DDM) & Tool Adapters
│   └── datasets/                  # Dataset loaders with chronological splitters
│
├── experiments/                   # Research Experiments & Protocols
│   ├── configs/                   # Experiment YAML configs (paper.yaml)
│   ├── datasets/                  # registry.yaml (dataset provenance & metadata)
│   ├── runners/                   # RQ1-RQ4, Ablation & Multi-seed runners
│   ├── statistics/                # Wilcoxon tests, bootstrap CIs, Holm-Bonferroni
│   ├── run_paper.py               # One-command end-to-end replication runner
│   └── audit_results.py           # Automated scientific integrity & red-team audit
│
├── results/                       # Machine-Readable Artifacts (Zero hardcoding)
│   ├── raw/                       # Raw experiment CSVs (RQ1-RQ4, ablations)
│   ├── statistics/                # summary_statistics.json
│   └── manifests/                 # Experiment provenance manifests (Git SHA, seeds)
│
├── figures/generated/             # Automated publication-grade vector/raster plots
├── tables/generated/              # Automated publication tables (CSV, LaTeX, Markdown)
├── tests/                         # Comprehensive 34-test verification suite
├── dashboard/                     # React + Vite Interactive Engineering Dashboard
└── research_audit/                # Red-team audit logs, claim-evidence matrix & scores
```

---

## 🚀 Quickstart & Installation

```bash
# Clone the repository
git clone https://github.com/RITHVIKDARISI/DRIFTGUARD.git
cd DRIFTGUARD

# Install Python dependencies
pip install -r requirements.txt
pip install matplotlib pyyaml psutil

# Run all 34 core and research verification tests
python run_tests.py
```

---

## 🧪 Reproducing Paper Experiments

DriftGuard provides a single-command research replication pipeline:

```bash
# Execute full paper replication (multi-seed, all RQs, figures, and tables)
python experiments/run_paper.py --config experiments/configs/paper.yaml

# Run quick smoke test verification
python experiments/run_paper.py --smoke

# Run specific research question
python experiments/run_paper.py --rq RQ1
```

### Automated Artifact Outputs
- **Figures**: Generated directly in [`figures/generated/`](figures/generated/) (ROC curves, reliability diagrams, delay vs FPR, EDS lead times, cost comparisons).
- **Tables**: Generated in CSV, LaTeX (`.tex`), and Markdown (`.md`) formats under [`tables/generated/`](tables/generated/).

---

## 🛡️ Scientific Integrity & Red-Team Audit

To guarantee scientific rigor, DriftGuard includes an automated integrity scanner that verifies zero hardcoded metrics, zero synthetic substitution in paper mode, and complete artifact traceability:

```bash
python experiments/audit_results.py
```

Output:
```text
======================================================================
 DRIFTGUARD RESEARCH-GRADE INTEGRITY & RED-TEAM AUDIT
======================================================================
[PASS] No Hardcoded Publication Claims in Codebase
[PASS] Raw Artifact: rq1_detection_raw.csv (Valid CSV)
[PASS] Raw Artifact: rq2_calibration_raw.csv (Valid CSV)
[PASS] Raw Artifact: rq3_eds_raw.csv (Valid CSV)
[PASS] Raw Artifact: rq4_economic_raw.csv (Valid CSV)
[PASS] Raw Artifact: ablation_raw.csv (Valid CSV)
[PASS] Statistical Artifacts & Hypothesis Tests (2 paired tests recorded)
[PASS] Publication Figures (All 6 figures verified)
[PASS] Publication Tables (All 8 tables verified in CSV/LaTeX/MD)
======================================================================
 AUDIT RESULT: ALL RESEARCH INTEGRITY CHECKS PASSED (100% READY)
======================================================================
```

---

## 📊 Evaluation & Baselines Supported

| Category | Implementations |
| :--- | :--- |
| **Statistical Drift** | Kolmogorov-Smirnov (KS), Population Stability Index (PSI), Maximum Mean Discrepancy (MMD), Wasserstein Distance |
| **Streaming Baselines** | Adaptive Windowing (ADWIN), Kolmogorov-Smirnov Sliding Window (KSWIN), Page-Hinkley, Drift Detection Method (DDM) |
| **Tool Baseline Adapters** | Evidently AI, NannyML, Alibi Detect |
| **Forecaster Architectures** | Logistic Regression, XGBoost, PyTorch LSTM, PyTorch Temporal Convolutional Network (TCN) |
| **Statistical Testing** | 95% Bootstrap Confidence Intervals, Paired Wilcoxon Signed-Rank Test, Rank-Biserial Effect Size, Holm-Bonferroni FWER Correction |

---

## 📜 License & Citation

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

```bibtex
@article{darisi2026driftguard,
  title={DriftGuard: Predictive Multi-View Data Drift Intelligence and Decision-Theoretic Mitigation for Production Machine Learning},
  author={Darisi, Rithvik},
  journal={arXiv preprint},
  year={2026}
}
```
