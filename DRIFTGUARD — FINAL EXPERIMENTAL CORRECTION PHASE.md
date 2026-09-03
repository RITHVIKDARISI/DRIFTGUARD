# DRIFTGUARD — FINAL EXPERIMENTAL CORRECTION PHASE
## Target: Move Current Repository from ~63/100 to 85–90/100 Research Readiness

Repository:
`https://github.com/RITHVIKDARISI/DRIFTGUARD`

Do NOT rebuild the repository.

Do NOT redesign the UI.

Do NOT replace genuine unfavorable results with favorable results.

Do NOT fabricate results.

The repository already contains substantial research infrastructure. The purpose of this phase is to correct the remaining methodological weaknesses and produce defensible paper evidence.

---

# GLOBAL SCIENTIFIC RULES

Apply these rules to every prompt below.

1. Never hardcode a benchmark result.
2. Never substitute an expected/default AUC, Brier score, latency, p-value, lead time, cost saving, or detection delay.
3. If a metric cannot be calculated, return `NaN`, `None`, or mark the experiment invalid.
4. Never alter a result because DriftGuard loses.
5. Test thresholds and hyperparameters must be selected using training/validation data only.
6. Test data must remain untouched until final evaluation.
7. No future information may enter features used at time `t`.
8. PAPER mode must never silently fall back to generated/synthetic data.
9. Synthetic evidence and real-world evidence must always be clearly separated.
10. Every result must be traceable to raw experiment artifacts.
11. No paper claim may exceed what the underlying experiment actually establishes.
12. Existing frontend design should be preserved.
13. Existing working functionality should not be destroyed.
14. Run tests after every major change.
15. Preserve unsuccessful runs in the raw result artifacts.

---

# PROMPT 1 — REBUILD RQ2 AROUND ACTUAL FUTURE MODEL PERFORMANCE DEGRADATION

The current RQ2 experiment still derives the target from future KS drift.

This must be replaced completely.

The primary research target should be:

\[
y_{t,H}
=
\mathbf{1}
[
M_{\text{ref}} - M_{t+H} > \delta
]
\]

for classification metrics where higher is better.

For regression:

\[
y_{t,H}
=
\mathbf{1}
[
M_{t+H} - M_{\text{ref}} > \delta
].
\]

Implement a new performance-label generation layer.

For every dataset:

1. train a downstream predictive model on the chronological training split;
2. establish reference performance on validation/reference data;
3. process the test stream chronologically;
4. compute downstream model performance on every labelled future window;
5. create degradation labels from actual downstream performance loss.

For classification support:

- F1;
- AUROC;
- balanced accuracy;
- optionally log loss.

Default paper target should preferably be F1 or balanced accuracy for class-imbalanced datasets.

For regression support:

- MAE;
- RMSE.

Create a module such as:

```text
driftguard/evaluation/performance_tracker.py
```

with something like:

```python
class WindowPerformanceTracker:
    fit_reference(...)
    evaluate_window(...)
    build_future_degradation_labels(...)
```

The RQ2 runner must no longer contain:

```python
raw_future_ks
```

or construct `y` from future KS.

Instead it should produce raw window-level artifacts containing:

```text
dataset
seed
window_start
window_end
forecast_horizon
reference_metric
future_metric
performance_delta
true_degradation_label
```

Acceptance criteria:

- RQ2 target comes exclusively from actual downstream model performance;
- no future KS-derived target remains;
- temporal causality tests pass;
- target-generation unit tests cover classification and regression;
- no future data appears in current-window feature vectors;
- paper results regenerate successfully.

Do not optimize DriftGuard yet. First make the target scientifically correct.

---

# PROMPT 2 — REPLACE ALL PLACEHOLDER PDRI FEATURES WITH REAL SIGNALS

The current RQ2 feature vector includes constants and transformations such as:

```python
0.08
0.15
0.12
0.05
0.02
mean_ks * 0.9
```

These must not be used in paper experiments.

Build a proper feature extraction pipeline.

Create:

```text
driftguard/risk/signal_extractor.py
```

or an equivalent module.

For every current streaming window calculate genuine values for:

### Distribution view

```text
mean_ks
max_ks
mean_psi
max_psi
mmd
wasserstein
```

### Model uncertainty view

Use real downstream prediction uncertainty.

For probabilistic classifiers compute:

```text
mean predictive entropy
mean 1 - max class probability
prediction variance where applicable
margin uncertainty
```

For ensembles/models supporting it, optionally compute predictive variance.

### Explanation view

Compute:

```text
EDS score
SHAP attribution Wasserstein shift
SHAP feature rank instability
```

### Temporal view

Compute:

```text
recent performance trend
drift metric slope
rolling drift volatility
historical instability
forecasted drift severity
```

Performance trend must use only labels that would already have arrived under the configured feedback delay.

Do not use future labels.

Create one canonical feature schema.

For example:

```python
RISK_FEATURES = [
    "mean_ks",
    "max_ks",
    "mean_psi",
    "max_psi",
    "mmd",
    "wasserstein",
    "predictive_entropy",
    "confidence_margin",
    "eds_score",
    "shap_rank_instability",
    "performance_trend",
    "forecasted_drift_severity"
]
```

Acceptance criteria:

- every feature shown above has a computation path;
- zero constants pretending to be measured signals;
- zero simple aliases such as `max_ks = mean_ks * 1.2`;
- raw experiment files contain the actual signal values for every window;
- add unit tests proving each signal responds sensibly to controlled changes.

---

# PROMPT 3 — IMPLEMENT STRICT TRAIN / VALIDATION / TEST CALIBRATION

Correct `CalibratedPDRI`.

The current method accepts:

```python
X_val
y_val
```

but does not truly use those arrays for calibration.

Implement genuine temporal three-way separation:

\[
Train
\rightarrow
\text{fit base estimator}
\]

\[
Validation
\rightarrow
\text{fit probability calibrator}
\]

\[
Test
\rightarrow
\text{evaluate exactly once}.
\]

Do not use standard shuffled cross-validation for paper time-series experiments.

Implement explicit calibration wrappers for:

### Platt scaling

Fit logistic calibration:

\[
P(y=1|s)
=
\sigma(as+b)
\]

on validation predictions.

### Isotonic regression

Fit isotonic calibration on validation predictions.

Use training data only for the base classifier.

Validation data may select:

- base estimator;
- calibration method;
- alert threshold.

Test data may not influence any selection.

Calculate:

```text
AUROC
AUPRC
Brier
NLL
ECE
calibration slope
calibration intercept
```

Produce reliability-diagram artifacts.

Acceptance criteria:

- `X_val` and `y_val` are actually used;
- no shuffled calibration CV in PAPER mode;
- add explicit leakage tests;
- model-selection and calibration decisions saved in experiment manifests;
- test metrics generated only after model/calibration selection is frozen.

---

# PROMPT 4 — REBUILD RQ1 USING GENUINE DEGRADATION-RISK TRAINING AND FAIR THRESHOLDS

The current RQ1 DriftGuard forecaster is pretrained using random synthetic arrays and labels based largely on KS.

Replace this.

Train DriftGuard's degradation-risk forecaster using historical training/validation streams labelled using the real performance-degradation procedure from Prompt 1.

Use:

\[
R_{t,H}
=
P(
\Delta M_{t+H} > \delta
\mid
Z_{t-L:t}
).
\]

The RQ1 research question should become:

> Does forecasting future model degradation provide earlier useful warning than reactive drift detectors at comparable false-positive rates?

Implement threshold selection on validation data.

Do not use a manually fixed:

```python
0.40
```

for the final paper experiment.

Compare methods at:

### Approach A — Matched FPR

Find thresholds such that methods operate near the same false-positive rate.

Example target FPRs:

```text
1%
2.5%
5%
10%
```

### Approach B — Threshold curves

Evaluate detection quality over a range of thresholds.

For each method report:

```text
detection rate
false positive rate
false alarms per 10k windows/events
precision
recall
mean delay
median delay
lead time relative to performance degradation
ARL0 where appropriate
missed degradation events
```

Crucially, measure delay against:

```text
actual performance-degradation onset
```

not merely injected distribution-shift onset.

Save one raw row per:

```text
dataset
seed
drift type
severity
detector
threshold
FPR target
```

Acceptance criteria:

- no randomly generated pretraining labels;
- no fixed unvalidated DriftGuard alert threshold;
- matched-FPR comparison exists;
- performance-degradation onset is recorded;
- RQ1 is rerun from real output probabilities.

---

# PROMPT 5 — REPLACE CUSTOM STREAMING BASELINES WITH MAINTAINED REFERENCE IMPLEMENTATIONS

The current repository contains custom implementations labelled ADWIN, KSWIN, Page-Hinkley and DDM.

For final paper experiments use maintained external implementations whenever available.

Prefer:

```python
river.drift.ADWIN
river.drift.KSWIN
river.drift.PageHinkley
```

and equivalent maintained DDM/EDDM implementations where available.

Create adapters such as:

```text
driftguard/benchmark/reference_baselines/
    river_adwin.py
    river_kswin.py
    river_page_hinkley.py
    ddm_adapter.py
```

Record:

```text
library
version
parameters
input signal
thresholds
alert timestamps
```

Do not delete custom implementations if they are useful for educational/demo purposes.

Rename them clearly:

```text
CustomADWINApproximation
CustomKSWINImplementation
```

if retained.

Final paper tables should compare against the reference implementations.

Also validate why ADWIN/KSWIN currently appear to detect almost nothing.

Run parameter sensitivity using validation data rather than arbitrary tuning.

Acceptance criteria:

- paper baseline uses maintained library implementation;
- exact package version recorded;
- reasonable baseline operation confirmed on controlled known drifts;
- no baseline deliberately configured to perform badly.

---

# PROMPT 6 — REBUILD RQ3 AROUND MEASURED PERFORMANCE DEGRADATION ONSET

The current RQ3 uses:

```python
degradation_onset = start_idx
```

where `start_idx` is the injected drift start.

This is scientifically incorrect.

Replace it.

For every stream:

1. train the downstream model;
2. compute streaming model performance with labels;
3. determine the first statistically/persistently meaningful performance degradation point.

Define:

\[
t_{deg}
=
\min_t
\{
M_{ref} - M_t > \delta
\}
\]

with configurable persistence requirement.

Example:

```text
degradation must persist for >= 2 or 3 consecutive windows
```

Then separately record:

```text
t_eds
t_ks
t_psi
t_mmd
t_wasserstein
t_degradation
```

Calculate:

\[
Lead_{EDS}
=
t_{deg} - t_{EDS}
\]

and:

\[
Lead_{KS}
=
t_{deg} - t_{KS}.
\]

Allow negative lead values.

Do NOT clamp:

```python
max(0, ...)
```

for paper analysis.

Negative lead means the detector fires after degradation and is scientifically meaningful.

Evaluate four families of scenarios:

1. strong covariate drift with little performance effect;
2. concept drift with weak marginal feature shift;
3. explanation/relationship shift preceding degradation;
4. stationary/no meaningful drift.

Also evaluate:

```text
EDS-only
SHAP Wasserstein-only
rank-instability-only
Full EDS
No EDS
```

Acceptance criteria:

- `degradation_onset = start_idx` removed;
- lead time can be positive or negative;
- actual downstream performance is recorded window-by-window;
- EDS contribution to degradation forecasting is quantitatively tested.

---

# PROMPT 7 — REMOVE SHAP FALLBACKS FROM PAPER MODE AND MAKE EDS DETERMINISTIC

The current SHAP tracker still falls back to:

```python
(X - mean) * 0.1
```

if TreeExplainer fails.

This must not occur in PAPER mode.

Introduce mode-aware behavior.

### DEMO mode

Fallback may be allowed if clearly labelled:

```text
is_shap_fallback = true
```

### PAPER mode

If SHAP cannot be computed:

```text
mark experiment invalid
record failure reason
do not produce EDS result
```

or use a valid explainer appropriate for the model.

Support:

- TreeExplainer for tree models;
- LinearExplainer for linear models where applicable;
- another documented SHAP explainer only when computationally feasible.

Also make subsampling deterministic.

Replace global:

```python
np.random.choice(...)
```

with an explicitly seeded RNG:

```python
rng = np.random.default_rng(seed)
```

Record:

```text
SHAP explainer type
sample count
random seed
fallback status
```

Acceptance criteria:

- no fake SHAP approximation in PAPER results;
- deterministic EDS under same seed/config;
- SHAP failures visible in manifests;
- reproducibility test confirms repeated EDS run gives same result.

---

# PROMPT 8 — BUILD TRUE SYSTEM ABLATIONS

The current ablation study uses random matrices and does not actually disable several named components.

Replace the paper ablation runner.

Ablations must execute the actual DriftGuard streaming pipeline.

Implement configurable pipeline switches:

```python
enable_forecast
enable_eds
enable_uncertainty
enable_mmd
enable_wasserstein
enable_feedback
enable_online_adaptation
use_fixed_pdri
enable_cost_policy
```

Then run:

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

Each configuration must produce a demonstrably different execution path.

For example:

### NO_EDS

EDS features are absent/zeroed before training and inference.

### NO_FEEDBACK

Delayed labels never update calibration/weights/model.

### NO_ONLINE_ADAPTATION

Model parameters remain frozen after initial training.

### NO_COST_POLICY

Intervention uses a fixed risk threshold rather than decision-theoretic optimization.

Use the same:

```text
datasets
temporal splits
seeds
drift trajectories
```

for every paired comparison.

Measure:

```text
AUROC
AUPRC
Brier
ECE
detection lead
FPR
total cost
regret
```

Acceptance criteria:

- no random `X_full = np.random.uniform(...)` as the main paper ablation;
- each named ablation changes real system behavior;
- matched-pair raw artifacts exist;
- statistics can compare FULL against every ablation.

---

# PROMPT 9 — CONNECT RQ4 TO ACTUAL DRIFTGUARD PREDICTIONS

The current RQ4 experiment generates artificial low-risk and high-risk probability streams.

Replace the main paper RQ4 experiment.

Use DriftGuard's actual held-out test predictions:

```text
R_t = degradation_risk_probability
```

from RQ2/RQ1.

Use actual future degradation labels from Prompt 1.

Feed those probabilities into:

```python
DecisionTheoreticCostModel
```

Compare:

```text
DriftGuard decision-theoretic policy
Never intervene
Always retrain
Fixed threshold
Reactive detector policy
Forecast-only threshold policy
Oracle
```

Calculate:

```text
total normalized operational cost
cumulative regret vs oracle
number of interventions
unnecessary interventions
missed degradations
failure exposure
retraining count
rollback count
monitoring escalation count
```

Run a cost-ratio sensitivity grid.

For example:

\[
C_{miss}/C_{retrain}
\in
\{2,5,10,20,50,100\}.
\]

Do not describe arbitrary domain cost constants as actual real-world dollars.

Use two result layers:

### Primary

Normalized costs.

### Secondary

Illustrative USD scenarios clearly labelled as assumptions.

Acceptance criteria:

- RQ4 consumes actual DriftGuard predictions;
- no independently generated random risk-probability stream in the main experiment;
- cost policy evaluated on the same test streams as prediction experiments;
- cost assumptions recorded in manifest.

---

# PROMPT 10 — ADD REAL-WORLD DATASETS AND STRICT PAPER DATA ENFORCEMENT

The current registry is not sufficient for strong paper evidence.

Build a real-data paper benchmark with at least 5 real datasets where legally/accessibly feasible.

Prioritize publicly usable datasets.

Suggested accessible options:

### Drift benchmarks

- Electricity
- Airlines
- Covertype
- Weather

### Transportation

- NYC Taxi across multiple months

### Fraud / finance

- IEEE-CIS Fraud Detection if available locally
- Credit Card Fraud dataset with a clearly documented temporal protocol
- Jane Street or Optiver only if dataset access/licensing permits

### Healthcare

Use MIMIC-IV only if proper authorized local access is available.

Do not redistribute restricted data.

Update:

```text
experiments/datasets/registry.yaml
```

For every dataset record:

```text
dataset name
source
URL/source description
license/access restriction
real_or_synthetic
sample count
feature count
target
timestamp field
task type
chronological split
preprocessing
missing-value strategy
class distribution
```

Fix the dataset loader.

In PAPER mode:

```python
missing real dataset
→ DatasetUnavailableError
```

Never:

```python
missing real dataset
→ DomainDataGenerator
```

Synthetic fallbacks may remain only in DEMO mode.

Add a test that deliberately removes a real paper dataset and confirms the paper pipeline fails.

Acceptance criteria:

- at least 5 genuine real datasets in the final benchmark where feasible;
- zero paper-mode synthetic fallbacks;
- real and synthetic experiments saved separately;
- dataset provenance table generated automatically.

---

# PROMPT 11 — RUN 20-SEED CONTROLLED EXPERIMENTS AND PROPER REAL-DATA UNCERTAINTY

The current committed statistical artifact uses only one seed.

Upgrade the experimental protocol.

For controlled synthetic/semi-synthetic drift experiments run:

```text
20 independent seeds
```

preferably:

```text
1–20
```

or a documented deterministic list.

For real datasets use:

- repeated rolling-origin evaluation;
- multiple temporal segments/folds where meaningful;
- bootstrap over independent streams/segments rather than pretending one seed creates independent real datasets.

Calculate:

```text
mean
median
standard deviation
95% bootstrap CI
```

For matched comparisons use:

```text
paired Wilcoxon signed-rank test
```

Apply:

```text
Holm-Bonferroni
```

across each comparison family.

Calculate effect size.

Do not treat different domains as interchangeable independent repetitions without clearly stating the aggregation level.

Produce statistics separately for:

```text
per-dataset
cross-dataset aggregate
per-drift-type
per-severity
```

Acceptance criteria:

- `seeds_evaluated` contains all executed synthetic seeds;
- raw result row counts correspond to the expected experiment grid;
- statistical tests are based on matched observations;
- effect sizes and adjusted p-values generated from raw artifacts.

---

# PROMPT 12 — FIX ALL REMAINING FALLBACK METRICS AND STRENGTHEN THE SCIENTIFIC INTEGRITY GUARD

Perform repository-wide search for any scientific result fallback.

Known examples include patterns equivalent to:

```python
auc = 0.90
auc = 0.75

if no_latency:
    latency = 10.0
```

Remove all benchmark-result fallbacks.

For invalid metrics use:

```python
np.nan
```

or structured:

```json
{
    "status": "INVALID",
    "reason": "single_class_test_target",
    "value": null
}
```

For AUROC with one test class:

```text
AUROC = NaN
```

not:

```text
AUROC = 1.0
```

For missing latency:

```text
NaN
```

not a default latency.

For missing model fit:

```text
mark experiment failed
```

rather than returning a heuristic probability unless explicitly running DEMO mode.

Strengthen:

```text
tests/test_scientific_integrity.py
```

Beyond scanning old specific constants.

Add semantic checks for suspicious patterns:

```text
except ...: return numeric constant
else numeric metric constant
fallback_auc
fallback_brier
fallback_latency
benchmark_default
empirical_default
```

Scan:

```text
driftguard/
experiments/
dashboard/
scripts/
```

not only a subset.

Acceptance criteria:

- zero numerical publication-result fallbacks;
- invalid experiments are explicit;
- integrity guard covers experiment runners too;
- tests still pass.

---

# PROMPT 13 — CONNECT THE DASHBOARD TO PAPER ARTIFACTS, NOT THE LEGACY LIVE EVALUATOR

The dashboard has improved, but the final research view should distinguish:

### Live demo benchmark

from:

### Paper experiment results

Create two data sources or clearly separate modes.

For the research-results view load aggregated artifacts generated from:

```text
results/aggregated/
results/statistics/
```

rather than rerunning the lightweight legacy evaluator.

Display:

```text
dataset
number of seeds/runs
real vs synthetic
metric mean
95% CI
adjusted p-value where relevant
effect size
```

Never display:

```text
+X events lead
```

as positive-looking UI if the actual lead is negative.

Use neutral formatting.

If DriftGuard loses:

```text
DriftGuard: 372.9 events
KS: 132.1 events
```

display exactly that.

Do not automatically add green styling to DriftGuard.

Acceptance criteria:

- paper dashboard reflects saved paper artifacts;
- losing results display neutrally;
- confidence intervals visible;
- no numerical benchmarks live in JSX.

---

# PROMPT 14 — REASSESS THE MULTIVIEW GATED MODEL WITHOUT FORCING IT INTO THE PAPER

The current multi-view gated model underperforms flat concatenation in the committed synthetic test.

Do not force it to become the headline model.

Re-evaluate it on the newly corrected real degradation task.

Compare:

```text
Logistic flat concatenation
XGBoost
LSTM
TCN
Multi-view gated fusion
Legacy weighted PDRI
```

Use:

```text
same training data
same temporal validation
same test data
same feature set
same degradation labels
```

Measure:

```text
AUROC
AUPRC
Brier
ECE
NLL
runtime
```

If multi-view gating does not outperform or provide a meaningful interpretability advantage, mark it as:

```text
negative/ablation finding
```

and use the empirically best simpler model.

Do not add complexity solely for novelty.

Acceptance criteria:

- paper model selected from validation evidence;
- no architectural favoritism;
- negative results preserved;
- final method description reflects whichever model is actually supported.

---

# PROMPT 15 — FINAL FULL PAPER EXPERIMENT RUN

After Prompts 1–14 are complete, execute the full corrected experiment package.

Do not modify methodology during this run.

Run:

### Controlled experiments

- 12 drift scenarios where supported;
- 20 seeds;
- multiple severities;
- multiple forecast horizons.

### Real experiments

- all available real benchmark datasets;
- chronological evaluation;
- repeated temporal segmentation where appropriate.

Run:

```text
RQ1
RQ2
RQ3
RQ4
system ablations
model architecture comparisons
horizon sensitivity
cost sensitivity
runtime profiling
```

Generate:

```text
results/raw/
results/aggregated/
results/statistics/
results/manifests/
figures/generated/
tables/generated/
```

Then run:

```bash
python experiments/audit_results.py
```

Do not edit any raw result after generation.

Do not rerun selectively because a result is unfavorable.

If a run fails, preserve:

```text
failure status
stack trace/log
config
seed
```

Acceptance criteria:

- every table traces to raw rows;
- every figure traces to aggregates;
- every statistic traces to matched raw runs;
- no manual benchmark values;
- complete manifests.

---

# PROMPT 16 — FINAL SKEPTICAL REVIEWER AUDIT

Perform a new audit from scratch.

Ignore the existing self-reported `93/100` score.

Act as a skeptical reviewer for:

- strong IEEE/Springer conference;
- Q2 applied ML journal;
- Q1 MLOps/data-mining venue.

Score independently:

1. novelty;
2. problem importance;
3. methodological correctness;
4. performance-degradation target validity;
5. temporal leakage protection;
6. calibration rigor;
7. real-data evidence;
8. controlled synthetic evidence;
9. baseline authenticity;
10. RQ1 fairness;
11. EDS evidence;
12. economic-policy validity;
13. ablation validity;
14. statistical power;
15. reproducibility;
16. implementation quality;
17. claim/evidence integrity;
18. limitations.

Create:

```text
research_audit/final_external_style_review.md
```

Also rebuild:

```text
research_audit/claim_evidence_matrix.csv
```

For every major claim include:

```text
Claim
RQ
Dataset
Raw result path
Aggregate path
Statistical test
Figure/table
Supported / Partially Supported / Unsupported
```

Any unsupported claim must be removed or weakened.

Do not modify results to support claims.

---

# PROMPT 17 — FINAL READINESS GATE

Only after the reviewer audit, determine whether the repository has reached approximately 90/100.

Use the following strict gate.

Do NOT award >=90 unless ALL critical conditions hold:

### Scientific integrity

- zero hardcoded results;
- zero scientific metric fallbacks;
- unfavorable results preserved.

### Central methodology

- degradation risk target derives from actual downstream model performance;
- no future-KS proxy target;
- no temporal leakage;
- true validation calibration.

### Real-world evidence

- >=5 real datasets where feasible;
- strict paper-mode provenance;
- chronological evaluation.

### Controlled evidence

- multiple drift types;
- multiple severities;
- >=20 synthetic seeds.

### Baselines

- maintained ADWIN/KSWIN/Page-Hinkley implementations;
- actual external tools when claimed.

### RQ1

- matched-FPR or threshold-curve comparison;
- delay measured relative to performance degradation.

### RQ2

- AUROC;
- AUPRC;
- Brier;
- ECE;
- NLL;
- calibrated degradation probability.

### RQ3

- EDS lead relative to actual performance loss;
- proper EDS ablation.

### RQ4

- actual DriftGuard predictions feed economic policy;
- cost sensitivity;
- regret analysis.

### Ablations

- actual system components disabled;
- not synthetic random-matrix placeholders.

### Statistics

- confidence intervals;
- paired tests;
- Holm correction;
- effect sizes.

### Reproducibility

- one-command pipeline;
- raw artifacts;
- manifests;
- tables;
- figures;
- CI.

If any major criterion remains incomplete, report the actual lower score.

Do not automatically output 90+.

The score must follow the evidence.

---

# DESIRED FINAL SCIENTIFIC FORMULATION

The final paper should revolve around:

\[
R_{t,H}
=
P
\left(
M_{\mathrm{ref}}
-
M_{t+H}
>
\delta
\mid
Z_{t-L:t}
\right)
\]

where:

\[
Z_t
=
[
D_t,
U_t,
E_t,
T_t
]
\]

and:

- \(D_t\): distribution-drift signals;
- \(U_t\): model-uncertainty signals;
- \(E_t\): explanation-drift signals;
- \(T_t\): temporal/history signals.

Then use:

\[
a_t^*
=
\arg\min_{a \in A}
E[
C(a,Y_{t+H})
].
\]

The core novelty should not be "we detect drift."

It should be closer to:

> A calibrated multi-signal framework for forecasting future model-performance degradation under delayed feedback and converting that risk into cost-aware mitigation decisions.

Do not claim the formulation is novel until the literature review verifies it.

---

# IMPORTANT EXECUTION ORDER

Run the prompts in this order:

```text
1  RQ2 target
2  Real features
3  Calibration
4  RQ1
5  Baselines
6  RQ3
7  SHAP
8  Ablations
9  RQ4
10 Real datasets
11 Statistics
12 Integrity cleanup
13 Dashboard
14 Multiview evaluation
15 Final experiments
16 Reviewer audit
17 Readiness gate
```

Do not jump directly to the final experiments.

The corrected target and signal pipeline must come first.