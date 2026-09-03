# DRIFTGUARD — RESEARCH-GRADE TRANSFORMATION PLAN
## Goal: Move repository from ~35/100 to ~90/100 paper-submission readiness

Repository:
`https://github.com/RITHVIKDARISI/DRIFTGUARD`

You are working on an existing project. Do NOT rebuild the project from scratch and do NOT destroy the current UI or architecture.

The purpose of these prompts is to transform DriftGuard from a polished research prototype into a scientifically defensible experimental framework suitable for a strong IEEE/Springer conference or journal submission.

---

# GLOBAL RULES FOR EVERY PROMPT

These rules apply to every stage.

1. Never hardcode experimental results.
2. Never fabricate benchmark metrics.
3. Never replace an unfavorable result with a fallback result.
4. Never alter a chart to make DriftGuard visually outperform a baseline.
5. Never claim statistical significance unless a statistical test was actually executed.
6. Never call an emulated baseline "ADWIN", "DDM", "Evidently", "NannyML", etc. unless the real implementation is actually being executed.
7. Every number shown in the benchmark dashboard must originate from a saved experiment artifact.
8. Every paper claim must be traceable to:
   - experiment configuration,
   - raw result,
   - aggregation code,
   - generated table or figure.
9. Preserve the current frontend design unless a change is required to make results scientifically correct.
10. Do not silently fall back from real datasets to synthetic datasets during paper experiments.
11. If a real paper dataset is unavailable, clearly mark the experiment as unavailable rather than generating fake substitute results.
12. Keep demo mode and paper-experiment mode separate.
13. Tests must verify computation correctness, not assert predetermined research conclusions.
14. If DriftGuard loses against a baseline, record the result exactly as observed.
15. Use fixed random seeds only for reproducibility, never for engineering a favorable result.
16. All important experiment parameters must be configurable.
17. New code should remain modular, documented, typed where reasonable, and compatible with the existing package structure.
18. Before finishing each stage, run relevant tests and show exactly what changed.
19. Do not delete useful existing functionality unnecessarily.
20. Do not modify unrelated frontend pages.

---

# PROMPT 1 — REMOVE ALL SCIENTIFIC HARDCODING

Audit the entire DRIFTGUARD repository and remove every hardcoded scientific result, fallback benchmark value, fabricated comparison, unsupported statistical claim, and UI rule that guarantees DriftGuard appears superior.

Focus particularly on:

- `driftguard/benchmark/evaluator.py`
- `dashboard/src/components/BenchmarkView.jsx`
- `driftguard_full_report.md`
- benchmark-related API routes
- tests that assert predetermined research outcomes

Current known problematic patterns include:

```python
domain_rq1_benchmarks = {...}
```

hardcoded:

```python
pdri_brier_score = 0.042
ks_only_brier_score = 0.128
psi_only_brier_score = 0.115
pdri_auc = 0.942
ks_auc = 0.785
earlier_warning_lead_samples = 80
```

and fixed latency results such as:

```python
12.4
145.2
0.8
158.4
```

Also remove frontend structures such as:

```javascript
domainBenchmarks
rq2ChartData
```

and any logic equivalent to:

```javascript
// Ensure DriftGuard predictive delay is lower
```

Remove unsupported UI claims such as:

- p < 0.001
- 99.98% availability
- 64% fewer false retrains
- fixed NannyML/Evidently/ADWIN AUC values
- fixed economic savings
- fixed EDS lead time

Do NOT replace these with different constants.

Instead:

1. benchmark API returns only genuinely computed results;
2. dashboard renders only those values;
3. unavailable values appear as `N/A`, `Not evaluated`, or similar;
4. benchmark test suite validates schemas, bounds and deterministic reproduction, not that DriftGuard must win;
5. reports clearly distinguish current verified evidence from future/unrun experiments.

Create a repository-wide automated guard test that scans benchmark source/UI code for known prohibited hardcoded publication metrics and fails if they are reintroduced.

Acceptance criteria:

- zero predetermined benchmark outcome values;
- zero code paths replacing bad results with favorable results;
- zero unsupported significance claims;
- dashboard renders backend experiment data only;
- all tests pass;
- preserve current UI styling.

Do not move to new methodology yet. First clean the scientific integrity layer completely.

---

# PROMPT 2 — CREATE PAPER EXPERIMENT MODE

Create a strict separation between:

1. DEMO MODE
2. PAPER EXPERIMENT MODE

Demo mode can retain synthetic fallback behavior for usability.

Paper mode must never silently fall back to synthetic data.

Implement something like:

```python
ExperimentMode.DEMO
ExperimentMode.PAPER
```

or an equivalent clean configuration system.

In PAPER mode:

- requested real datasets must exist;
- missing required data must produce a clear error;
- dataset metadata must be recorded;
- model configuration must be recorded;
- random seed must be recorded;
- Git commit SHA should be recorded where possible;
- timestamp and environment information should be recorded;
- package versions should be saved;
- no dashboard placeholder values are allowed.

Create a structured experiment configuration schema.

Example:

```yaml
experiment_name: rq1_real_drift
mode: paper

dataset:
  domain: transportation
  name: nyc_taxi
  source: real
  temporal_split: true

window:
  size: 500
  stride: 100

forecast:
  horizon: 4
  sequence_length: 8

seed: 42
```

Create:

```text
experiments/
    configs/
    runners/
    utils/
```

Do not yet change the mathematical method.

Acceptance criteria:

- paper experiments fail if required real data is unavailable;
- every run produces a machine-readable metadata manifest;
- demo still works normally;
- existing API/UI is preserved.

---

# PROMPT 3 — REDESIGN THE FORECAST TARGET

The current DriftGuard forecaster predicts future drift metric severity, effectively future mean KS, while naming it `forecasted_drift_prob`.

Replace this scientifically incorrect semantics.

Create two clearly separated tasks:

## Task A — Drift Severity Forecasting

Regression target:

\[
D_{t,H}
\]

where the future drift severity is explicitly defined.

Possible target:

\[
D_t =
w_1 KS_t +
w_2 PSI_t +
w_3 MMD_t +
w_4 W_t
\]

or another clearly documented severity definition.

The output must be named:

```python
forecasted_drift_severity
```

not probability.

## Task B — Performance Degradation Forecasting

This is the primary research task.

For each streaming window calculate model performance when delayed labels are available.

Define degradation label:

\[
y_{t,H}
=
1[
M_{ref} - M_{t+H} > \delta
]
\]

For classification:

- F1 degradation
- AUROC degradation
- balanced accuracy degradation

For regression:

- normalized RMSE increase or MAE increase

Make degradation threshold configurable.

Train the forecaster to estimate:

\[
p_{t,H}
=
P(y_{t,H}=1 | Z_{t-L:t})
\]

where the temporal signal includes:

- KS
- PSI
- MMD
- Wasserstein
- uncertainty
- EDS
- historical performance trend
- optional drift derivatives

Rename this output:

```python
degradation_risk_probability
```

Ensure the classifier's probability is genuinely probabilistic rather than clipped regression output.

Implement:

- logistic baseline
- XGBoost classifier
- LSTM classifier
- TCN classifier

Do not introduce a transformer yet.

Create tests proving:

- output probabilities ∈ [0,1];
- target construction is temporally causal;
- no future information leaks into input windows;
- labels correspond to future degradation;
- regression severity and classification risk are never confused.

Preserve backwards-compatible demo functionality where practical.

---

# PROMPT 4 — REBUILD PDRI AS CALIBRATED DEGRADATION RISK

Redesign PDRI.

The current weighted heuristic is not strong enough for the paper.

Do not delete the old version immediately. Rename it:

```python
LegacyHeuristicPDRI
```

and implement:

```python
CalibratedPDRI
```

The research PDRI should estimate:

\[
R_t =
P(
\text{performance degradation within horizon } H
)
\]

using the available signals.

Candidate inputs:

```text
mean_ks
max_ks
mean_psi
max_psi
mmd
wasserstein
model_uncertainty
historical_instability
eds_score
shap_rank_instability
performance_trend
forecasted_drift_severity
```

Operational cost must NOT be a PDRI input.

Compare:

- logistic regression
- XGBoost
- LightGBM if already compatible
- LSTM
- TCN

Implement probability calibration:

- Platt scaling
- isotonic regression

Optionally beta calibration if it can be added cleanly.

Evaluate:

- AUROC
- AUPRC
- Brier score
- log loss/NLL
- ECE
- calibration slope
- calibration intercept

Create reliability-diagram data.

Do not decide beforehand which model wins.

Select the final PDRI estimator based on validation data only.

Use temporal train/validation/test splits.

Prevent leakage.

Acceptance criteria:

- no fixed PDRI weights used for paper results;
- risk is probabilistically meaningful;
- calibration is fitted only on validation data;
- test data never influences training/calibration/model selection.

---

# PROMPT 5 — FIX THE ECONOMIC DECISION MODEL

Redesign the mitigation decision layer so probability estimation and economic decision-making are separate.

Current conceptual form contains cost inside the risk score and multiplies by cost again.

Correct it.

Use:

\[
R_t =
P(\text{future degradation})
\]

then:

\[
R_t C_{miss} > C_{action}
\]

for binary action.

Then generalize to multiple actions:

```text
CONTINUE_MONITORING
INCREASE_FREQUENCY
SHADOW_DEPLOYMENT
RETRAIN_MODEL
ROLLBACK
```

For each action define:

- direct intervention cost;
- expected residual failure probability;
- downtime cost where applicable;
- compute cost;
- recovery cost where applicable.

Implement:

\[
a_t^*
=
\arg\min_a E[C(a,Y_{t+H})]
\]

Store assumptions separately from empirical observations.

Do NOT call assumed-domain values "real savings."

Use terminology such as:

```text
simulated expected cost
expected utility
decision-theoretic cost
```

unless actual financial data exists.

Implement economic evaluation metrics:

- cumulative cost;
- cumulative regret;
- unnecessary interventions;
- missed degradation events;
- intervention rate;
- mean intervention lead time.

Add cost sensitivity analysis over:

\[
C_{miss}/C_{action}
\]

ratios.

Acceptance criteria:

- no cost double counting;
- paper can separate predictive quality from economic assumptions;
- simulation assumptions are clearly configurable;
- economic results are generated from experiment trajectories.

---

# PROMPT 6 — IMPLEMENT REAL STREAMING DRIFT BASELINES

Replace emulated baselines with genuine implementations.

Use trustworthy libraries such as River where appropriate.

Implement actual versions of:

- ADWIN
- KSWIN
- Page-Hinkley
- DDM if supported correctly
- EDDM if supported correctly
- HDDM where available

Retain simple baselines:

- KS
- PSI
- MMD
- Wasserstein

Do not call custom mean-shift heuristics ADWIN.

Create common interface:

```python
class DriftDetector:
    reset()
    update(...)
    detect(...)
    metadata()
```

Every detector must record:

- implementation library;
- version;
- parameters;
- timestamp of first alert;
- all alert timestamps.

Run unit tests on controlled synthetic streams with known onset.

Do not assert DriftGuard is better.

Assert only that each detector behaves according to expected interface and can identify an obvious known shift.

---

# PROMPT 7 — IMPLEMENT REAL TOOL BASELINES

Create proper optional integrations for:

- Evidently
- NannyML
- Alibi Detect

Do not emulate them.

If a library does not provide an equivalent metric/task, document that and exclude that comparison rather than fabricating one.

Create adapters:

```text
driftguard/benchmark/tool_adapters/
    evidently_adapter.py
    nannyml_adapter.py
    alibi_adapter.py
```

Each adapter must expose:

```python
evaluate_window(...)
```

and normalized experiment metadata.

Record exact package versions.

Dashboard must display a baseline only when that baseline was actually executed.

If NannyML is unavailable, dashboard should say:

```text
NannyML — Not evaluated in this run
```

Never substitute a fixed result.

---

# PROMPT 8 — BUILD CONTROLLED DRIFT GENERATION SUITE

Expand the synthetic benchmark into a scientifically controlled drift generator.

Implement:

1. covariate drift;
2. concept drift;
3. label/prior shift;
4. abrupt drift;
5. gradual drift;
6. incremental drift;
7. recurring drift;
8. local/subpopulation drift;
9. variance-only drift;
10. correlation-structure drift;
11. noisy/non-actionable distribution fluctuation;
12. recovery/reversion after drift.

Every generated stream must include ground-truth metadata:

```json
{
  "drift_type": "gradual_concept",
  "start_index": 5000,
  "end_index": 8000,
  "severity": 1.0,
  "affected_features": ["f1", "f3"],
  "changes_target_function": true
}
```

Test severities:

```text
0.25
0.50
0.75
1.00
1.50
2.00
```

Use multiple stream lengths.

Write tests proving the generator creates the intended statistical/concept changes.

Do not tune the generated streams specifically for DriftGuard.

---

# PROMPT 9 — BUILD REAL DATASET BENCHMARK LAYER

Create a formal real-data benchmark module.

Support the existing target domains plus standard drift datasets.

Preferred datasets:

## Transportation
NYC Taxi, multiple months, temporally ordered.

## Fraud
IEEE-CIS if locally available.

## Finance
Jane Street / Optiver if locally available.

## Healthcare
MIMIC-IV if authorized and locally available.

## Standard drift benchmarks
Add accessible datasets such as:

- Electricity
- Airlines
- Covertype
- Weather

Use legal/licensed download strategies only.

Create dataset registry:

```text
experiments/datasets/registry.yaml
```

Store:

- dataset name;
- source;
- license/access notes;
- sample count;
- features;
- target;
- temporal field;
- preprocessing;
- split rules.

Paper mode must never silently generate synthetic replacements.

Use chronological splits:

```text
train
validation
test
```

not random splits when time order exists.

Create dataset summary table automatically from registry metadata.

---

# PROMPT 10 — BUILD TRUE RQ1 DETECTION EXPERIMENT

Rewrite RQ1 scientifically.

Research question:

"Does DriftGuard provide earlier degradation warning than reactive drift detectors at comparable false-alarm rates?"

Do not compare detection delay alone.

For every method measure:

- detection rate;
- false positive rate;
- false alarms per 10,000 events;
- precision;
- recall;
- mean detection delay;
- median detection delay;
- early warning lead time;
- missed drifts;
- ARL0 where appropriate.

For DriftGuard define an alert threshold using validation data only.

For fair comparison either:

A. match false-positive rates,

or

B. produce curves over thresholds.

Run:

```text
dataset × drift_type × severity × seed × detector
```

Save every run.

Do not aggregate in memory only.

Output one raw row per experiment.

Example:

```csv
dataset,drift_type,severity,seed,detector,fpr,detection_delay,...
```

Remove all RQ1 fallback logic permanently.

---

# PROMPT 11 — BUILD TRUE RQ2 CALIBRATION EXPERIMENT

Rewrite RQ2.

Evaluate future degradation prediction rather than fixed representative states.

For every test window store:

```text
true_degradation
predicted_risk
ks_score
psi_score
mmd_score
wasserstein
eds
uncertainty
```

Compare:

- calibrated PDRI;
- logistic baseline;
- KS only;
- PSI only;
- MMD only;
- uncertainty only;
- forecast-only model.

Calculate using actual arrays:

- AUROC;
- AUPRC;
- Brier;
- NLL;
- ECE;
- calibration slope;
- calibration intercept.

Generate reliability diagram data.

No fixed values.

Add confidence intervals via bootstrap.

---

# PROMPT 12 — BUILD TRUE RQ3 EDS EXPERIMENT

Rewrite RQ3 to scientifically test Explanation Drift Score.

Create experiments where:

### Scenario A
Strong covariate drift but little/no concept degradation.

### Scenario B
Concept drift with weak marginal feature drift.

### Scenario C
Attribution ranking shifts before noticeable performance degradation.

### Scenario D
No meaningful drift.

For each stream record:

```text
t_eds_alert
t_distribution_alert
t_performance_degradation
```

Compute:

\[
Lead_{EDS} =
t_{degradation} - t_{EDS}
\]

and:

\[
Lead_{Stat} =
t_{degradation} - t_{statistical}
\]

Run ablations:

- SHAP Wasserstein only;
- rank instability only;
- combined EDS;
- EDS removed.

Evaluate whether EDS improves future-degradation prediction.

Learn or validate EDS component weighting instead of fixing arbitrary `0.6/0.4` without justification.

Make SHAP subsampling reproducible with explicit RNG.

In PAPER mode, if SHAP fails, fail the EDS experiment or explicitly mark it failed.

Do NOT silently substitute:

```python
(X - mean) * 0.1
```

as SHAP.

---

# PROMPT 13 — BUILD TRUE RQ4 ECONOMIC POLICY EXPERIMENT

Evaluate cost-aware mitigation against policies:

- never intervene;
- always retrain;
- fixed threshold;
- reactive detector policy;
- forecast threshold policy;
- DriftGuard decision-theoretic policy.

For each experimental trajectory calculate:

- total cost;
- regret relative to oracle;
- number of interventions;
- unnecessary interventions;
- missed degradation events;
- total failure exposure;
- retraining count;
- rollback count.

Evaluate many cost ratios.

Do not report one arbitrary USD number as universal savings.

Produce normalized cost results plus illustrative domain-specific scenarios.

Distinguish:

```text
normalized experimental result
```

from:

```text
illustrative USD scenario
```

Clearly label assumptions.

---

# PROMPT 14 — BUILD ABLATION STUDY

Create complete DriftGuard ablations.

At minimum evaluate:

```text
FULL
NO_FORECAST
NO_EDS
NO_UNCERTAINTY
NO_MMD
NO_WASSERSTEIN
NO_FEEDBACK
NO_ONLINE_ADAPTATION
FIXED_PDRI
NO_COST_POLICY
```

Also compare forecasters:

```text
Logistic
XGBoost
LSTM
TCN
```

And horizon:

```text
H = 1
H = 2
H = 4
H = 8
```

Use the same splits/seeds across matched comparisons.

Output ablation raw results and an aggregated table.

Do not select only favorable ablations.

---

# PROMPT 15 — RUN MULTI-SEED STATISTICAL EVALUATION

Build the statistics layer.

For synthetic experiments use at least:

```text
20 seeds
```

unless computationally prohibitive.

For expensive real-data experiments use at least enough repeated temporal folds/bootstrap repetitions to estimate uncertainty.

Calculate:

- mean;
- median;
- standard deviation;
- 95% bootstrap CI.

For paired algorithm comparisons use appropriate tests such as:

- Wilcoxon signed-rank test.

Apply:

- Holm-Bonferroni correction

for multiple comparisons.

Report effect sizes.

Implement statistics in code.

Save:

```text
results/statistics/*.csv
```

and:

```text
results/statistics/*.json
```

Never hardcode `p < ...`.

Dashboard/report should render statistical claims from these artifacts only.

---

# PROMPT 16 — ADD EXPERIMENT ARTIFACT SYSTEM

Every paper experiment must persist artifacts.

Create:

```text
results/
    raw/
    aggregated/
    statistics/
    manifests/
```

Use stable filenames derived from:

```text
experiment
dataset
method
seed
timestamp/config hash
```

Raw results must never be overwritten silently.

Each experiment manifest should include:

- config;
- dataset metadata;
- seed;
- git commit;
- Python version;
- package versions;
- platform;
- start/end time;
- success/failure status.

Add a content/config hash for reproducibility.

The benchmark dashboard/API must read aggregated artifacts rather than contain benchmark values itself.

---

# PROMPT 17 — GENERATE PAPER FIGURES AUTOMATICALLY

Create figure-generation scripts based solely on saved result files.

Generate:

1. detection-delay vs false-positive-rate plot;
2. degradation-risk ROC;
3. precision-recall curve;
4. reliability diagram;
5. Brier/ECE comparison;
6. EDS lead-time distribution;
7. cost/regret comparison;
8. ablation plot;
9. horizon sensitivity;
10. severity robustness;
11. runtime distribution;
12. dataset-wise performance plot.

Store in:

```text
figures/generated/
```

Use publication-quality labels and vector formats where possible.

Do not manually type results into plotting scripts.

---

# PROMPT 18 — GENERATE PAPER TABLES AUTOMATICALLY

Create scripts that generate:

```text
tables/generated/
```

including:

### Table 1
Dataset characteristics.

### Table 2
Detector comparison.

### Table 3
Degradation prediction/calibration.

### Table 4
EDS evaluation.

### Table 5
Economic policy evaluation.

### Table 6
Ablations.

### Table 7
Runtime/memory complexity.

### Table 8
Statistical significance/effect size.

Generate both:

```text
CSV
LaTeX
Markdown
```

from aggregated results.

No table should contain manually entered performance numbers.

---

# PROMPT 19 — ADD TRUE RUNTIME BENCHMARKING

Replace fixed latency metrics with measured runtime statistics.

Use:

```python
time.perf_counter_ns()
```

or equivalent robust measurement.

Benchmark independently:

- drift engine;
- forecasting;
- PDRI;
- EDS;
- mitigation;
- full pipeline.

Run warmup iterations.

Then run at least 100 repeated measurements where practical.

Report:

- mean;
- median;
- p95;
- p99;
- standard deviation.

Measure memory usage where feasible.

Record hardware/environment metadata.

Do not claim "production SLA compliance" unless an SLA has a justified definition.

Use wording such as:

```text
measured runtime under benchmark hardware
```

instead.

---

# PROMPT 20 — ADD RESEARCH-GRADE TESTING

Rework the test suite.

Unit tests should test behavior and mathematics.

Do NOT write tests equivalent to:

```python
assert driftguard_auc > baseline_auc
```

unless the test is specifically testing a tiny deterministic fixture where superiority is mathematically expected.

Tests should instead cover:

- leakage prevention;
- target generation;
- temporal splits;
- calibration;
- detector reset;
- experiment schema;
- artifact persistence;
- no hardcoded fallback;
- deterministic seeds;
- cost calculation;
- manifest generation;
- metric calculations;
- CI-safe lightweight benchmark smoke test.

Separate:

```text
tests/unit/
tests/integration/
tests/research_smoke/
```

Do not run the full paper benchmark during ordinary unit tests.

---

# PROMPT 21 — ADD GITHUB ACTIONS CI

Create:

```text
.github/workflows/ci.yml
```

Run:

- Python unit tests;
- research smoke tests;
- lint/import checks;
- frontend build;
- integrity guard against hardcoded benchmark values.

Optionally add:

```text
.github/workflows/reproducibility.yml
```

for manual execution of a small deterministic benchmark.

CI should never depend on restricted datasets.

---

# PROMPT 22 — REBUILD BENCHMARK DASHBOARD WITHOUT CHANGING ITS DESIGN

Keep the current dashboard aesthetics.

Do not redesign it unnecessarily.

Change its data logic.

The benchmark dashboard must:

- fetch actual saved experiment aggregates;
- show confidence intervals;
- show number of runs;
- show dataset source;
- show method implementation;
- clearly distinguish synthetic vs real results;
- show `N/A` for unavailable experiments;
- never contain benchmark arrays in JSX.

Add metadata such as:

```text
20 seeds
95% CI
Real dataset
Synthetic controlled drift
```

Where statistical significance exists, render:

```text
p_adj
effect size
```

from backend artifacts.

Do not display "publication ready" as a static claim.

Use neutral labels such as:

```text
Research Benchmark Results
```

---

# PROMPT 23 — ADD REPRODUCIBLE ONE-COMMAND PAPER PIPELINE

Create:

```bash
python experiments/run_paper.py --config experiments/configs/paper.yaml
```

The pipeline should:

1. validate datasets;
2. create experiment manifest;
3. run RQ1;
4. run RQ2;
5. run RQ3;
6. run RQ4;
7. run ablations;
8. aggregate raw results;
9. perform statistical tests;
10. generate figures;
11. generate tables;
12. generate final experiment summary.

Support:

```bash
--smoke
```

for quick validation.

Support:

```bash
--resume
```

for interrupted experiments.

Support:

```bash
--rq RQ1
```

for partial execution.

Never overwrite existing raw results unless explicitly requested.

---

# PROMPT 24 — ADD EXPERIMENT VALIDATION / RED-TEAM SCRIPT

Create:

```bash
python experiments/audit_results.py
```

It should automatically check:

- any result values embedded directly in benchmark UI;
- suspicious repeated identical metrics across unrelated datasets;
- missing raw artifacts;
- table values not traceable to raw data;
- figures newer/older than source results inconsistently;
- missing seeds;
- failed experiments;
- missing baseline implementations;
- synthetic fallbacks during paper mode;
- future-data leakage;
- identical train/test samples;
- invalid confidence intervals;
- statistical claims without test artifacts;
- impossible AUC/Brier combinations where detectable;
- empty ablation groups.

Output:

```text
PASS
WARN
FAIL
```

for each scientific-integrity check.

The paper pipeline should refuse to mark an experiment package complete when critical audit failures exist.

---

# PROMPT 25 — PERFORM FINAL RESEARCH RED-TEAM REVIEW

Do not modify code immediately.

Audit the entire repository as a skeptical Q1/Q2 journal reviewer.

Evaluate:

1. novelty;
2. data validity;
3. drift definitions;
4. probability calibration;
5. evaluation fairness;
6. leakage;
7. real-vs-synthetic claims;
8. baseline correctness;
9. statistical significance;
10. economic assumptions;
11. EDS validity;
12. ablations;
13. runtime evidence;
14. reproducibility;
15. README claims;
16. dashboard claims;
17. artifact traceability;
18. licensing/data usage;
19. limitations;
20. potential reviewer objections.

Create:

```text
research_audit/
    blockers.md
    major_issues.md
    minor_issues.md
    claim_evidence_matrix.csv
```

The claim-evidence matrix should look like:

```text
Claim | Experiment | Raw File | Aggregate File | Statistic | Figure/Table | Status
```

Mark claims without evidence as FAIL.

Do not change the evidence to make claims pass.

Instead change/remove unsupported claims.

---

# PROMPT 26 — FIX ALL FINAL RED-TEAM BLOCKERS

Now address the issues identified by the previous red-team audit.

Priority order:

1. evidence integrity;
2. experimental validity;
3. leakage;
4. unfair baselines;
5. statistical rigor;
6. reproducibility;
7. unsupported claims;
8. documentation;
9. UI.

Do not alter genuine results merely because they are unfavorable.

After fixes:

- rerun relevant experiments;
- regenerate aggregates;
- regenerate statistics;
- regenerate figures/tables;
- rerun `audit_results.py`;
- update claim-evidence matrix.

Target: zero critical FAIL entries.

---

# PROMPT 27 — PREPARE PAPER-READY REPOSITORY DOCUMENTATION

Update README into a research-reproduction README.

Include:

## Overview

## Research Questions

## Method

## Repository Structure

## Installation

## Demo Mode

## Paper Experiment Mode

## Dataset Setup

## Reproducing Experiments

## Results Artifact Structure

## Baselines

## Statistical Analysis

## Generating Figures

## Generating Tables

## Tests

## Limitations

## Citation

## License

Clearly state which datasets cannot be redistributed.

Do not advertise results that are not currently reproducible.

Remove inflated phrases such as:

```text
production-grade
publication-ready
state-of-the-art
```

unless directly defensible.

---

# PROMPT 28 — FINAL 90/100 ACCEPTANCE AUDIT

Perform the final publication-readiness evaluation.

Score 0–10 each:

1. novelty;
2. methodology;
3. real-data evidence;
4. controlled synthetic evidence;
5. baseline strength;
6. statistical rigor;
7. ablation strength;
8. reproducibility;
9. implementation quality;
10. claim/evidence integrity.

Do not inflate the score.

Target conditions before scoring >=90/100:

- zero hardcoded scientific results;
- zero forced favorable UI behavior;
- real ADWIN/KSWIN/Page-Hinkley baselines;
- genuine tool adapters where claimed;
- 5+ real datasets where feasible;
- 10+ controlled drift scenarios;
- 20 synthetic seeds;
- confidence intervals;
- corrected significance testing;
- effect sizes;
- genuine RQ1–RQ4 experiments;
- 8+ ablations;
- calibration evaluation;
- raw result artifacts;
- generated tables;
- generated figures;
- reproducible one-command pipeline;
- GitHub Actions;
- claim/evidence matrix;
- zero critical integrity audit failures.

Produce:

```text
research_audit/final_readiness.md
```

containing:

- final score;
- remaining weaknesses;
- realistic suitable venue level;
- whether paper writing can now begin.

Do NOT declare 90/100 unless the evidence justifies it.

---

# OPTIONAL PROMPT 29 — METHODOLOGICAL UPGRADE FOR Q1 POTENTIAL

Only perform this after the previous system is scientifically valid.

Investigate whether DriftGuard can gain another methodological contribution through learned multiview temporal risk fusion.

Design a model where:

\[
Z_t^{dist}
\]

encodes statistical drift,

\[
Z_t^{exp}
\]

encodes explanation drift,

\[
Z_t^{unc}
\]

encodes model uncertainty,

and temporal encoders independently process each view.

Fuse them with a gated mechanism:

\[
g_k =
\sigma(W_k h_k+b_k)
\]

\[
h =
\sum_k
\frac{g_k}
{\sum_j g_j}
h_k.
\]

Then estimate calibrated degradation risk:

\[
R_{t,H}
=
P(
\Delta M_{t+H}>\delta
\mid h
).
\]

The gates may provide interpretable evidence about which monitoring view mattered.

Compare against:

- flat concatenation;
- fixed weighted PDRI;
- XGBoost;
- LSTM;
- TCN.

Do NOT add complexity if it does not improve held-out results.

Only retain the model if the experiment establishes meaningful value.

---

# END STATE

The final repository should roughly contain:

```text
DRIFTGUARD/
│
├── driftguard/
│   ├── drift/
│   ├── eds/
│   ├── forecasting/
│   ├── risk/
│   ├── mitigation/
│   ├── benchmark/
│   └── ...
│
├── experiments/
│   ├── configs/
│   ├── datasets/
│   ├── runners/
│   ├── statistics/
│   ├── run_paper.py
│   └── audit_results.py
│
├── results/
│   ├── raw/
│   ├── aggregated/
│   ├── statistics/
│   └── manifests/
│
├── figures/
│   └── generated/
│
├── tables/
│   └── generated/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── research_smoke/
│
├── research_audit/
│   ├── blockers.md
│   ├── claim_evidence_matrix.csv
│   └── final_readiness.md
│
└── .github/
    └── workflows/
```

The central scientific formulation should become:

\[
R_{t,H}
=
P(
\text{model performance degradation within horizon }H
\mid
\text{distribution drift},
\text{uncertainty},
\text{explanation drift},
\text{history}
)
\]

followed by:

\[
a_t^*
=
\arg\min_a
E[
C(a,Y_{t+H})
].
\]

That should be the scientific heart of DriftGuard, rather than a manually weighted monitoring score.

The final system must be allowed to fail, lose against a baseline, or produce insignificant results. Scientific validity is more important than forcing favorable numbers.