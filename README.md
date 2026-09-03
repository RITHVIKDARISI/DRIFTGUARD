# DriftGuard: Project Overview & Architecture Blueprint

DriftGuard is a **proactive, predictive data drift intelligence framework** designed to solve a major challenge in production Machine Learning (ML) systems: **silent performance degradation due to data shift**.

> 📄 **Complete Technical Report**: For an in-depth 10-chapter breakdown of the theoretical derivations, mathematical formulations, benchmarks (RQ1–RQ5), empirical ablation studies, and deployment guide, see the [DriftGuard Full Engineering & Research Report](driftguard_full_report.md).

---

## 🎯 Project Aim & Problem Statement

Most production ML models suffer from "silent failures" where live data distributions shift over time (e.g., changes in user behavior, market regimes, or sensor noise), leading to declining accuracy. 

Existing MLOps monitoring tools are **reactive**—they tell you *if drift has already occurred* and *after* the model has already made incorrect predictions. 

**DriftGuard** transforms monitoring from reactive to **predictive** by:
1. **Forecasting future drift** before it impacts model performance.
2. **Quantifying risk** via the **Predictive Drift Reliability Index (PDRI)**.
3. **Tracking explanation drift** via the **Explanation Drift Score (EDS)** (SHAP value shifts).
4. **Automating mitigation** using a **cost-aware economic decision rule**.

---

## ⚙️ How It Works (The Core Mechanics)

DriftGuard functions as a unified pipeline structured around four major research contributions:

```mermaid
graph TD
    subgraph Live Stream Ingestion
        A[Kafka Live Event Stream] --> B[Spark Structured Streaming]
        B --> C[Sliding Window Buffer]
    end

    subgraph Analytics & Scoring Engines
        C --> D[Multi-Metric Drift Engine]
        C --> E[Baseline ML model]
        
        D --> F[Drift Forecaster LSTM/XGBoost]
        E --> G[Uncertainty Estimator]
        E --> H[EDS Engine SHAP Tracking]
        
        F --> I[PDRI Calculator]
        D --> I
        G --> I
        
        J[Delayed Ground Truth] --> K[Asynchronous Feedback Loop]
        K -->|Recalibrate Weights| I
    end

    subgraph Economic Decision & Response
        I --> L[Cost-Aware Mitigation Engine]
        H --> L
        L --> M{PDRI * C_miss > C_alert}
        M -->|Yes| N[Trigger Alert & Mitigation RETRAIN/ROLLBACK]
        M -->|No| O[Continue Monitoring]
    end
```

### 1. Multi-Metric Drift Engine
Measures the shift between a **reference baseline** dataset and the **live streaming window**:
*   **Univariate metrics**: Kolmogorov-Smirnov (KS) test statistics/p-values and Population Stability Index (PSI) computed on every feature.
*   **Multivariate metrics**: Maximum Mean Discrepancy (MMD) using RBF (Gaussian) kernels and average Wasserstein Distance across standard-scaled feature matrices.

### 2. Predictive Drift Forecasting
Instead of just measuring current drift, DriftGuard sequences historical drift metrics ($X_t$) to forecast the maximum future drift intensity ($Y_{t+H}$).
*   **Architectures**: Supports sequence-based PyTorch LSTMs, Temporal Convolutional Networks (TCNs), and XGBoost Regressors.
*   **Cold-Start Strategy**: Solves the initial zero-observation problem by pre-training models on synthetic drift variations with escalating severity.

### 3. Explanation Drift Score (EDS)
Measures how the model's inner reasoning changes, which can happen independently of raw input feature drift.
*   Computes SHAP value distributions on streaming windows.
*   Measures the average Wasserstein Distance of SHAP values.
*   Calculates Spearman's rank correlation coefficient ($\rho$) between reference and current feature importances to quantify feature ranking instability.
*   $\text{EDS Score} = 0.6 \times (\text{Mean SHAP Wasserstein} / 0.5) + 0.4 \times (1 - \rho)$.

### 4. Predictive Drift Reliability Index (PDRI)
A composite risk metric in $[0, 1]$ aggregating 8 operational sub-signals:
1. Kolmogorov-Smirnov drift ($d_{ks}$)
2. Population Stability Index ($psi$)
3. Maximum Mean Discrepancy ($mmd$)
4. Wasserstein Distance ($wasserstein$)
5. Model prediction uncertainty (calculated via ensemble variance of perturbed feature vectors)
6. Historical stability (rate of change of drift indicators over time)
7. Normalized operational cost
8. Forecasted future drift probability

### 5. Asynchronous Feedback Loop
When ground-truth labels arrive with delay, DriftGuard evaluates if the model performance degraded on those historical windows. It runs **Logistic Regression** or **XGBoost Classifier feature importances** on the sub-signal matrix against binary degradation labels to dynamically update and recalibrate PDRI sub-signal weights.

### 6. Cost-Aware Adaptive Mitigation Engine
Intervention triggers are decided economically rather than by arbitrary statistical thresholds.
*   **Rule**: Trigger active mitigation if $\text{PDRI} \times C_{miss} > C_{alert}$.
    *   $C_{miss}$: Estimated cost/losses of an unmitigated model failure (e.g., $12k in trading losses).
    *   $C_{alert}$: Infrastructure/clinician cost of triggering alerts/retraining (e.g., $250).
*   **Actions recommended**:
    *   `CONTINUE_MONITORING`: Risk is low.
    *   `INCREASE_FREQUENCY`: Sampling frequency is doubled due to elevated risk.
    *   `SHADOW_DEPLOYMENT`: Moderate-High risk; deploy a candidate shadow model.
    *   `RETRAIN_MODEL`: High risk combined with high explanation drift (EDS).
    *   `ROLLBACK`: Severe risk; roll back to a previously stable model version.
*   **Alert Dispatcher**: Generates and logs email/webhook payloads for MLOps and on-call teams.

---

## 📂 Implementation & Codebase Layout

The project is structured logically into reusable python modules, a REST API server, and a React frontend:

*   **`driftguard/`** — Core package
    *   [`__init__.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/__init__.py) — Exports core package versions.
    *   **`core/`** — Ingestion & Windowing
        *   [`domain_data.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/core/domain_data.py) — Loads production datasets from `data/<domain>/raw/` for **Finance** (regime shifts, Jane Street/Optiver), **Fraud** (concept shift, IEEE-CIS), **Healthcare** (population shift, MIMIC-IV), and **Transportation** (demand shift, NYC Yellow Taxi). If raw files are missing or malformed, it triggers a visible warning and switches to synthetic fallback. Classifies **Custom** as a sandbox/demo domain (4 drifted features out of 7, 3 stable features).
        *   [`windowing.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/core/windowing.py) — Manages live stream slide/stride and reference buffers.
    *   **`drift/`** — Statistical Drift Measures
        *   [`engine.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/drift/engine.py) — Computes the complete univariate and multivariate drift vectors.
        *   [`univariate.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/drift/univariate.py) — Kolmogorov-Smirnov test and PSI calculations.
        *   [`multivariate.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/drift/multivariate.py) — MMD and Wasserstein calculations.
    *   **`eds/`** — Model Explainability Monitoring
        *   [`SHAP_tracker.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/eds/SHAP_tracker.py) — Computes the Explanation Drift Score using SHAP.
    *   **`forecasting/`** — Machine Learning Forecasting Models
        *   [`models.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/forecasting/models.py) — Sequence models using PyTorch LSTMs or XGBoost.
        *   [`dataset_builder.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/forecasting/dataset_builder.py) — Converts sliding windows into time-series sequences of features and future targets.
        *   [`cold_start.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/forecasting/cold_start.py) — Pretrains forecasting models on synthetic scenarios.
    *   **`pdri/`** — Risk Scoring & Feedback
        *   [`calculator.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/pdri/calculator.py) — Computes composite PDRI scores and maps them to risk bands (LOW, MEDIUM, HIGH).
        *   [`weight_calibrator.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/pdri/weight_calibrator.py) — Logistic Regression and XGBoost weight estimators.
        *   [`feedback_loop.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/pdri/feedback_loop.py) — Manages delayed ground-truth buffers and triggers recalibration.
    *   **`mitigation/`** — Cost Models & Interventions
        *   [`cost_model.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/mitigation/cost_model.py) — Contains cost configurations ($C_{alert}, C_{miss}$) for each of the four domains.
        *   [`engine.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/mitigation/engine.py) — Implements the action selection logic.
        *   [`alerts.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/mitigation/alerts.py) — Dispatches alerts to MLOps/on-call engineers.
    *   **`models/`** — Baseline ML Models
        *   [`baseline_models.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/models/baseline_models.py) — Custom XGBoost/RandomForest classifiers with perturbation-based uncertainty estimation.
    *   **`streaming/`** — Stream Simulators
        *   [`kafka_spark_connector.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/streaming/kafka_spark_connector.py) — Emulates Kafka JSON brokers and Spark Structured micro-batches.
        *   [`pipeline.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/streaming/pipeline.py) — Ties connectors, encoders, estimators, calculators, and mitigation engines into a real-time event pipeline loop.
    *   **`db/`** — Database Layer
        *   [`database.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/db/database.py) — Setup of SQLAlchemy sessions.
        *   [`init_db.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/db/init_db.py) — Connects to Postgres / SQLite and seeds baseline records.
        *   [`models.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/db/models.py) — Tables: `domain_datasets`, `drift_events`, `pdri_calibration_logs`, `economic_mitigations`, `sla_violations` (SLA latency audits).
    *   **`api/`** — REST Server
        *   [`app.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/api/app.py) — FastAPI initialization.
        *   [`routes.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/api/routes.py) — API routes for status telemetry, manual domain switching, streaming steps, dataset inspection histograms, and benchmarking results.
    *   **`benchmark/`** — Scientific Validation (RQs)
        *   [`evaluator.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/benchmark/evaluator.py) — Benchmarks DriftGuard against classical baselines on detection delay (RQ1), PDRI performance (RQ2), EDS early warnings (RQ3), cost savings (RQ4), and runtime latencies.
        *   [`drift_injectors.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/benchmark/drift_injectors.py) — Gradually interpolates baseline samples to inject synthetic drift.
        *   [`classical_baselines.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/benchmark/classical_baselines.py) — Standard statistical detectors (KS-only, PSI-only, ADWIN).
        *   [`tool_baselines.py`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/driftguard/benchmark/tool_baselines.py) — Simulates reactive enterprise tools.

*   **`dashboard/`** — React Frontend Application
    *   [`package.json`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/package.json) — UI dependencies.
    *   **`src/`** — React code
        *   [`App.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/App.jsx) — Layout, tab switching, and state management.
        *   [`index.css`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/index.css) — Custom stylesheet.
        *   **`services/`**
            *   [`api.js`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/services/api.js) — Interface wrapping the fetch API.
        *   **`components/`**
            *   [`DomainSelectionHub.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/DomainSelectionHub.jsx) — Domain switcher card grid.
            *   [`ControlsPanel.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/ControlsPanel.jsx) — Controls batch injections and drift severity.
            *   [`EngineeringDashboard.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/EngineeringDashboard.jsx) — Technical charts of drift vectors, forecasting probabilities, and confidence intervals.
            *   [`BusinessDashboard.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/BusinessDashboard.jsx) — Displays mitigation actions, cost savings, and financial parameters.
            *   [`DatasetDriftInspector.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/DatasetDriftInspector.jsx) — Histograms comparing feature distributions in baseline vs. drifted data.
            *   [`BenchmarkView.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/BenchmarkView.jsx) — Renders bar charts comparing DriftGuard vs. classical/reactive monitors.
            *   [`AdminDashboard.jsx`](file:///c:/Users/rithv/Downloads/DRIFTGUARD/dashboard/src/components/AdminDashboard.jsx) — Displays logs, db statistics, and calibration coefficients.

*   **`run_demo.py`** — Starts the FastAPI uvicorn backend on port `8000`.
*   **`run_tests.py`** — Executes unit and pipeline integration tests.

---

## 🛠️ Technologies Used

| Category | Component / Library | Purpose |
| :--- | :--- | :--- |
| **Backend Framework** | FastAPI (uvicorn) | Powers the REST API server and handles live telemetry, data distributions, and configuration endpoints. |
| **Machine Learning** | PyTorch (`torch`) | Trains and evaluates deep learning forecasting models (LSTMs, TCNs). |
| **Gradient Boosting** | XGBoost (`xgboost`) | Fits sequence forecasters and calibrations models. |
| **Statistical Analysis** | SciPy (`scipy`) | Calculates KS-test statistics, Wasserstein distances, and Spearman rank correlations. |
| **Model Explainability**| SHAP (`shap`) | Tracks feature importance and explanation drift patterns (EDS). |
| **Data Processing** | Pandas & NumPy | Handles tabular matrices, sliding windows, and dataset generation. |
| **ORM & Database** | SQLAlchemy & SQLite/Postgres | Manages DB persistence, event audits, calibrations, and tables. |
| **Frontend Framework** | React.js (Vite) | Renders the dashboard and configuration dashboard. |
| **Visualizations** | Plotly.js / Chart.js | Renders live time-series charts, histograms, and benchmark comparisons. |
| **DevOps & Containers**| Docker & Docker Compose | Containerization of the PostgreSQL database, API backend, and dashboard. |

---

## 🚀 Execution & Verification Commands

To verify that the implementation works correctly:
1.  **Run the verification tests**:
    ```powershell
    python run_tests.py
    ```
2.  **Start the backend server**:
    ```powershell
    python run_demo.py
    ```
3.  **Start the frontend React client**:
    ```bash
    cd dashboard
    npm install
    npm run dev
    ```
