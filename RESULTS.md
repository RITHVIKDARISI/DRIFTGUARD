# Archived experimental results

The revised conference results, per-decision predictions and reproduction commands are in [revision/README.md](revision/README.md). This file describes the earlier evaluation.

This document aggregates the full experimental results, including data characteristics, detector comparisons, calibration metrics, EDS evaluations, and cost savings.

## Figures

### RQ1: Detection Delay vs False Positive Rate
![RQ1 Detection Delay](figures/generated/fig1_rq1_delay_vs_fpr.png)

### RQ2: Receiver Operating Characteristic (ROC)
![RQ2 ROC Curves](figures/generated/fig2_rq2_roc_curves.png)

### RQ2: Calibration Reliability (Brier & ECE)
![RQ2 Calibration](figures/generated/fig3_rq2_brier_ece_comparison.png)

### RQ3: Explanation Drift Score (EDS) Early Warning Lead Time
![RQ3 EDS Lead Time](figures/generated/fig4_rq3_eds_lead_time.png)

### RQ4: Economic Policy Cost & Regret
![RQ4 Cost Regret](figures/generated/fig5_rq4_cost_regret_comparison.png)

### Ablation Study
![Ablation Study](figures/generated/fig6_ablation_study.png)

## Tables

### table1_dataset_characteristics.md

| Dataset | Domain | Features | Split Strategy | License |
| --- | --- | --- | --- | --- |
| transportation_nyc_taxi | Transportation | 6 | chronological | Open NYC Government Data (Public Domain) |
| fraud_detection_benchmark | Fraud | 5 | chronological | Research License |
| finance_market_regime | Finance | 5 | chronological | Research License |
| healthcare_clinical_risk | Healthcare | 6 | chronological | Research De-identified Schema |

### table2_detector_comparison.md

| Detector | Delay (Mean) | Delay (Median) | Delay (Std) | Mean False Positives | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| ADWIN | 600.0 | 600.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DriftGuard_Forecaster | 372.917 | 425.0 | 232.901 | 0.0 | 0.583 | 0.583 |
| KSWIN | 600.0 | 600.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| KS_Only | 132.083 | 27.5 | 195.581 | 3.167 | 0.848 | 0.917 |
| PSI_Only | 173.333 | 117.5 | 193.112 | 0.75 | 0.898 | 0.917 |

### table3_degradation_calibration.md

| Model | Brier (Mean) | Brier (Std) | ECE (Mean) | ECE (Std) | AUROC (Mean) | AUROC (Std) | AUPRC (Mean) | AUPRC (Std) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CalibratedPDRI | 0.2788 | 0.0732 | 0.331 | 0.177 | 0.4297 | 0.473 | 0.584 | 0.2838 |
| KS_Only | 0.2745 | 0.0259 | 0.1142 | 0.0892 | 0.3222 | 0.0483 | 0.4522 | 0.0286 |
| Logistic_Baseline | 0.2503 | 0.0108 | 0.2088 | 0.1678 | 0.2539 | 0.3438 | 0.4712 | 0.2305 |
| MMD_Only | 0.3329 | 0.1122 | 0.2492 | 0.1921 | 0.3359 | 0.1793 | 0.4525 | 0.0859 |
| PSI_Only | 0.4533 | 0.0933 | 0.4638 | 0.0723 | 0.3828 | 0.2344 | 0.4603 | 0.0794 |

### table4_eds_evaluation.md

| Scenario | EDS Delay | Stat Delay | Lead Time (Samples) | EDS Score | Rank Correlation |
| --- | --- | --- | --- | --- | --- |
| Scenario_A_Covariate | 0.0 | 50.0 | 50.0 | 0.315 | 0.8 |
| Scenario_B_Concept | 0.0 | 600.0 | 600.0 | 0.193 | 1.0 |
| Scenario_C_Attribution_Shift | 0.0 | 600.0 | 600.0 | 0.184 | 1.0 |
| Scenario_D_Stationary | 0.0 | 600.0 | 600.0 | 0.284 | 0.8 |

### table5_economic_policy.md

| Policy | Mean Total Cost ($) | Mean Regret ($) | Unnecessary Actions | Missed Events |
| --- | --- | --- | --- | --- |
| Always_Retrain | 241062.5 | 87750.0 | 45.0 | 0.0 |
| DriftGuard_Economic | 180940.0 | 27627.5 | 33.25 | 0.0 |
| Fixed_Threshold_0.5 | 163062.5 | 9750.0 | 5.0 | 0.0 |
| Never_Intervene | 921250.0 | 767937.5 | 0.0 | 55.0 |
| Reactive_Policy | 153312.5 | 0.0 | 0.0 | 0.0 |

### table6_ablations.md

| Category | Configuration | Brier Score | ECE | AUROC |
| --- | --- | --- | --- | --- |
| component_ablation | FIXED_PDRI | 0.2001 | 0.2025 | 0.8544 |
| component_ablation | FULL | 0.0947 | 0.2023 | 0.9863 |
| component_ablation | NO_COST_POLICY | 0.0947 | 0.2023 | 0.9863 |
| component_ablation | NO_EDS | 0.127 | 0.2492 | 0.9725 |
| component_ablation | NO_FEEDBACK | 0.0947 | 0.2023 | 0.9863 |
| component_ablation | NO_FORECAST | 0.1386 | 0.1651 | 0.9258 |
| component_ablation | NO_MMD | 0.0922 | 0.2018 | 0.9918 |
| component_ablation | NO_ONLINE_ADAPTATION | 0.0947 | 0.2023 | 0.9863 |
| component_ablation | NO_UNCERTAINTY | 0.1003 | 0.1897 | 0.9753 |
| component_ablation | NO_WASSERSTEIN | 0.0922 | 0.1785 | 0.9835 |
| horizon_sensitivity | HORIZON_H1 | 0.0411 | 0.088 | 0.9211 |
| horizon_sensitivity | HORIZON_H2 | 0.102 | 0.125 | 0.9437 |
| horizon_sensitivity | HORIZON_H4 | 0.0769 | 0.1171 | 0.9749 |
| horizon_sensitivity | HORIZON_H8 | 0.117 | 0.111 | 0.9293 |
| model_architecture | FORECASTER_LOGISTIC | 0.1089 | 0.2807 | 0.9972 |
| model_architecture | FORECASTER_LSTM | 0.1414 | 0.2428 | 0.9253 |
| model_architecture | FORECASTER_TCN | 0.1215 | 0.2707 | 0.9795 |
| model_architecture | FORECASTER_XGBOOST | 0.0373 | 0.1137 | 0.975 |

### table7_runtime_complexity.md

| Module | Mean Latency (ms) | p95 Latency (ms) | p99 Latency (ms) |
| --- | --- | --- | --- |
| Multi-Metric Drift Engine | 6.692 | 11.685 | 12.795 |
| Calibrated PDRI Estimation | 1.174 | 1.991 | 3.547 |
| Decision-Theoretic Mitigation | 0.031 | 0.041 | 0.084 |

### table8_statistical_significance.md

| Comparison | Wilcoxon Statistic | p-value | Rank-Biserial Effect Size (r) | Holm-Bonferroni Alpha | Significant |
| --- | --- | --- | --- | --- | --- |
| CalibratedPDRI vs KS_Only (AUC) | 3.0 | 0.625 | 0.0 | 0.025 | False |
| CalibratedPDRI vs PSI_Only (AUC) | 4.0 | 0.875 | 0.5 | 0.05 | False |
