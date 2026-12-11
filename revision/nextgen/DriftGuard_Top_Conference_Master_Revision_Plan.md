# DriftGuard — Top-Tier Conference Reviewer Report & Master Revision Plan

**Review date:** 11 December 2026 (IST)  
**Repository:** https://github.com/RITHVIKDARISI/DRIFTGUARD  
**Reviewed snapshot:** [`7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137`](https://github.com/RITHVIKDARISI/DRIFTGUARD/commit/7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137) (`main`)  
**Current manuscript:** `revision/paper/DriftGuard_Budget.tex` and `revision/paper/confirmatory_section.tex`  
**Audience:** Authors, research collaborators and Codex implementation agent  
**Review standard:** Simulated NeurIPS / ICML / KDD / AAAI / ICDM / ECML PKDD research-paper panel; not an official conference review.  
**Decision:** Major methodological revision before a top-tier full algorithm-paper submission.  
**Scope:** Review and actionable plan only. Proposed experiments, thresholds and methods below are not completed work or guaranteed acceptance criteria of any venue.

---

## 0. Executive decision and non-negotiable priorities

DriftGuard has moved from a drift-monitoring prototype to a technically meaningful study of performance forecasting, delayed supervision and budgeted maintenance. Its strongest contribution today is the explicit distinction between forecasting degradation of a fixed classifier and estimating the incremental utility of adapting a live classifier. Its strongest weakness is that the learned adaptation policies do not consistently beat basic periodic retraining or incremental learning under the stated budgets. A new locked holdout fails the prespecified superiority criterion.

**Do not submit the present work as a superior adaptation algorithm.** A candid empirical/negative-results paper is a plausible alternative if the protocol, breadth and insights are sufficiently strong for the chosen track. For an algorithm paper, the revision must earn its claims through new evidence. No score, positive result, novelty claim, or acceptance outcome should be manufactured.

The sequence is: (1) archive and audit current evidence; (2) formalize the action-benefit problem; (3) implement and diagnose a small, credible new method; (4) compare under real resource budgets; (5) freeze the complete protocol before exposing new holdouts; (6) run and audit the confirmation; (7) rewrite the manuscript around the actual findings; (8) complete independent artifact and venue checks.

### Critical blockers, ranked

| ID | Priority | Blocker | Consequence | Minimum closure evidence |
|---|---|---|---|---|
| B01 | P0 | Locked Bike Sharing endpoint failed | No validated superiority claim | Preserve failure; new frozen algorithm and independent test with prespecified success or narrow claims |
| B02 | P0 | Risk is not action benefit | Main scientific premise incomplete as algorithm | Action-specific, delayed, multi-horizon benefit estimates and diagnostic calibration |
| B03 | P0 | Equal update opportunities are not equal resources | Efficiency claims unsupported | Full-cost matched-budget experiments and accounting audit |
| B04 | P0 | High overlap with prior adaptation work | Weak novelty | Explicit differential contribution; strong comparators and analysis |
| B05 | P0 | Baselines win most primary comparisons | Weak algorithm evidence | Beat credible validation-selected baseline under primary matched budget on genuinely new evidence, or abandon superiority claim |
| B06 | P0 | Final integrated package not verified | Submission risk | Complete extended PDF, generated tables, audit and reviewer access |
| B07 | P1 | Single history per dataset; repeated rows are not replications | Generalization and inference weak | More independent streams and generator seeds; hierarchical analysis |
| B08 | P1 | Timing is local and resource estimates incomplete | No production-cost conclusion | Full local pipeline and separate deployment limitations |
| B09 | P1 | Mostly logistic models and record-count clocks | Narrow scope | Independent nonlinear model family; time semantics and sensitivity |
| B10 | P1 | Uncertainty under shift and fallback not demonstrated | Safety claims unsupported | Calibrated benefit uncertainty, selective decision diagnostics and baseline fallback |

## 1. Verified evidence and current status

### 1.1 Evidence provenance

- [Pinned submission evidence register](https://github.com/RITHVIKDARISI/DRIFTGUARD/blob/7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137/revision/SUBMISSION_EVIDENCE.md).
- [Pinned budget manuscript](https://github.com/RITHVIKDARISI/DRIFTGUARD/blob/7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137/revision/paper/DriftGuard_Budget.tex).
- [Pinned additional-evaluation section](https://github.com/RITHVIKDARISI/DRIFTGUARD/blob/7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137/revision/paper/confirmatory_section.tex).
- [Original hard-budget comparison](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48741386120), [RCCDA-cap budget evidence](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48750869021), [incremental comparison](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48786604349).
- [Locked additional evaluation](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48788570613), job `149995239988`, [artifact 16523734776](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48788570613/artifacts/16523734776). Job logs explicitly report success and primary outcomes.
- [Earlier named/blind submission package](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48787267511) predates the locked evaluation. Its nine-page PDFs passed automated checks according to the evidence register, not the final extended package.

**Verified in review:** latest main SHA, manuscript text, evidence register, completion of locked workflow, logged results and causal tests. **Not independently verified:** every raw ledger row, all source-code paths, external reproduction, final extended PDF layout and complete bibliography metadata. No execution or repository modification is claimed for this report. The register includes a `12 December 2026` heading even though the review date is December 11; reconcile dates using UTC/IST timestamps.

### 1.2 Primary locked follow-up results

Same 12.5% maintenance-opportunity fraction, one-block delay, repeat 0; all methods score identical blocks within a stream. Numbers below are from actual Actions logs. The opportunity count is equal within a stream, but accepted updates and computation differ.

| Stream | Blocks | Opportunities | Periodic errors | OnlineSGD errors | Adaptive errors | GuardedHybrid errors | Best |
|---|---:|---:|---:|---:|---:|---:|---|
| Bike Sharing (locked) | 215 | 26 | 1870 | 2948 | 2669 | 2167 | Periodic |
| Electricity | 563 | 70 | 6545 | 7012 | 6572 | 6763 | Periodic |
| Occupancy | 254 | 31 | 613 | 67 | 2297 | 344 | OnlineSGD |
| Weather | 224 | 28 | 2364 | 2380 | 2366 | 2398 | Periodic |

Bike Sharing: GuardedHybrid has 297 additional mistakes versus Periodic (+15.88% relative error), and 781 fewer versus OnlineSGD. The locked criterion required fewer errors than **both**. It failed. For paired circular block bootstrap length 8, GuardedHybrid minus Periodic is +1.381 errors/block, interval [0.279, 3.182]; versus OnlineSGD it is −3.633, interval [−5.279, −1.488]. These are within-history descriptive intervals, not evidence across populations. Periodic pooled F1 = 0.744884, GuardedHybrid = 0.721787, OnlineSGD = 0.611901, Adaptive = 0.522626 on Bike Sharing. The latter three exploratory streams have been inspected and are not independent confirmation.

### 1.3 Resource evidence and its interpretation

Bike Sharing primary repeat 0 (CPU totals include monitored local stages, not setup/validation or full production latency):

| Method | Errors | Full fits | SGD steps | Accepted changes | Training rows | Total CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Periodic | 1870 | 26 | 0 | 26 | 26624 | 214.28 |
| OnlineSGD | 2948 | 0 | 26 | 26 | 832 | 25.21 |
| Adaptive | 2669 | 26 | 0 | 26 | 26624 | 946.14 |
| GuardedHybrid | 2167 | 26 | 26 | 17 | 27456 | 205.17 |

This is one timing repeat, not a robust timing ranking. GuardedHybrid trains two candidates per opportunity even when neither is accepted. Adaptive pays significant monitoring overhead. Report these costs, the other repeats, setup and validation separately. Do not infer energy or financial savings from CPU time alone.

The workflow reported 180,480 records and 576 exact-opportunity comparisons; these include repeat policies and timing replays. Earlier budget and incremental runs reported 222,034 and 70,116 decision-policy records respectively. None is an independent sample-size count. The earlier primary experiments use a different split from the locked follow-up, so do not merge their raw errors in one comparative table.

### 1.4 Strengths worth preserving

Chronological splits; explicit information clock; causal perturbation tests; frozen/live separation; shared eligible test examples; exact-opportunity controls; saved decision logs; retained negative outcomes; published RCCDA-cap adaptation clearly distinguished from original reproduction; timing repeats; a locked study with a stated failure criterion. These are substantive strengths, not substitutes for efficacy.

## 2. Five simulated senior reviewer reports and meta-review

Scoring scale: 1–3 weak; 4–5 significant weakness; 6–7 promising but unresolved; 8 strong; 9 exceptional; 10 rare. Scores are qualitative judgments, not empirical metrics or official conference ratings. The overall estimate is not a calibrated acceptance probability.

| Dimension | Current /10 | Evidence-based reason |
|---|---:|---|
| Problem importance | 9.2 | Real maintenance decisions under delayed supervision |
| Idea quality | 8.3 | Useful distinction between forecasting and adaptation |
| Novelty | 6.5 | Prior resource-aware and proactive methods already exist |
| Technical soundness | 7.8 | Clear protocol; benefit and action-state limitations remain |
| Experimental design | 8.2 | Chronological and locked tests; resource mismatch |
| Algorithm efficacy | 4.5 | Confirmatory criterion failed; simple baselines win |
| Comparator coverage | 7.5 | Stronger than original, but adaptations and model diversity limited |
| Statistical inference | 7.0 | Paired temporal intervals; no strong cross-stream inference |
| Computational evaluation | 7.5 | Measured local stages; no strict equal-compute test |
| Independent confirmation | 6.5 | One locally locked history, negative result |
| Reproducibility | 8.5 | CI and detailed evidence; external replication unverified |
| Generalization | 5.5 | Few histories and narrow learner families |
| Overall | 6.6 | Promising research foundation, not a strong full algorithm paper |
| Top-tier readiness | 5.0 | Scientific blockers and final artifact checks |

### R1 — Novelty and positioning (6.5/10; weak reject)

**Major R1.1:** Resource-constrained adaptation and proactive adaptation predate DriftGuard. A combination of KS/PSI/attributions, logistic forecasting and ridge benefit estimation is not itself a major contribution. **Required revision:** Formalize the action-specific conditional utility under delayed feedback; distinguish forecast, candidate utility, resource allocation and identification. Create a related-work matrix with assumptions and exact differences, not just method names. Demonstrate whether the new controller is better than a simple cost-aware gate and strong budgeted baselines. Closure: novelty memo, precise claim and at least one empirically or theoretically supported difference.

**Major R1.2:** Nonidentification is currently illustrated, not a complete theory contribution. Establish a formal proposition and clarify its scope, then prove a useful conditional property (budget feasibility or an uncertainty-based dominance bound) with explicit assumptions. Do not label a simple observation a novel impossibility theorem without checking prior work.

**Minor:** Stop describing the system as purely label-free; delayed labeled feedback is essential in several components. Use `label-delayed` or `partially label-informed` as appropriate. Explain the application in one paragraph with an example.

### R2 — ML methodology (7/10; borderline)

**Major R2.1:** Frozen-classifier F1 breach is not live model performance and not necessarily a good adaptation target. Retain it as an auxiliary forecast, then add live-state features and action-specific reward targets. Ablate frozen versus live versus combined state. Closure: target equations, causal timing diagram, exact information-set tests and forecast/benefit metrics separately.

**Major R2.2:** Historical counterfactual age samples and one-step ridge estimates may not reflect future deployed model states. Construct development-only policy rollouts; train separate action estimators or a shared action-conditioned predictor on reachable states. Evaluate multiple horizons; never let subsequent chosen actions leak into labels for a fixed-action effect. Explicitly define what happens after each action when calculating its future reward.

**Major R2.3:** A two-block candidate selection window can overreact to recent data; test whether variance, class support, lagged concept and model age explain the failures. Compare shrinkage, longer rolling validation, stationary fallback and uncertainty gating. Candidate comparison must count all training work, including rejected candidates.

**Minor:** F1 instability in small or single-class blocks needs explicit sensitivity; include mistake/log-loss targets and fixed threshold selection. Calibration is not guaranteed under arbitrary shift.

### R3 — Experimental evidence (5.5/10; reject)

**Major R3.1:** Confirmatory criterion failed; the result must appear prominently in the paper. Diagnose on now-exploratory data, never change the old endpoint retroactively. Lock new unseen streams after the revised method and analysis are finalized.

**Major R3.2:** Four single histories cannot support broad generalization, and repeated timing runs do not provide extra accuracy observations. Add independent public histories with verified causal features and independent simulation seeds with known drift mechanisms. Analyze stream-level paired effects, not pooled record pseudo-replication.

**Major R3.3:** Compare competitive methods with equal information, identical scoring examples and independently selected validation configurations. Include strong periodic policies at every budget, incremental updates, standard stream classifiers, and a faithful published comparison where feasible.

**Minor:** Prespecify handling of single-class blocks, empty windows, infeasible budgets, missing feedback, dataset exclusions and undefined metrics. Include event counts, failure modes, per-stream effects and all seeds.

### R4 — Systems / resource efficiency (7.5/10; borderline)

**Major R4.1:** Exact maintenance opportunities are not equivalent CPU, memory, training rows or latency. Introduce a genuine resource ledger and primary cost-matched policy comparison. If costs are predictable only approximately, distinguish deterministic work-budget guarantees from measured CPU consumption.

**Major R4.2:** Monitoring, candidate fit, selection, inference, preprocessing, failure costs, setup and validation have different costs. Include all policy-dependent online work; separate offline one-time work and amortized scenarios. Report robust median and tail latency across repeats with hardware/threads fixed and isolated process memory. Do not treat RSS as policy-specific without isolation.

**Major R4.3:** Known horizon forced spending may be impractical. Add an anytime token-bucket or rolling-window budget; test unused budget and deadline failure. Force exact utilization only as a controlled secondary comparison.

**Minor:** Distinguish work units (rows, gradients, fits) from actual compute; no economic claims without validated conversion.

### R5 — Reproducibility, statistics and research integrity (8.5/10; weak accept on artifact quality)

**Major R5.1:** Good CI evidence is not independent replication. Pin code, input checksums, environment, protocol, output schema and full artifact hash; arrange reproduction on a separate clean machine without hidden local state. Preserve every failure and old artifact.

**Major R5.2:** The latest manuscript source has conditional includes and earlier named/blind builds. Compile the complete extended paper from a clean checkout and inspect every page; align narrative with generated tables. Separate named and blind reviewer materials according to venue rules, removing identity-bearing metadata only from review copies.

**Major R5.3:** Correct future-dated evidence headings and audit all bibliography fields from authoritative sources. Declare actual author approval, licensing, conflicts, funding, and AI disclosure if required by venue; do not infer approval from a file.

**Minor:** Report actual independent unit counts, confidence interval construction, exact seeds and data split timestamps. Do not upload private manuscripts to external detectors without permission; similarity checks are not a validity criterion and no numerical score is guaranteed.

### Area chair synthesis

Votes: R1 weak reject, R2 borderline, R3 reject, R4 borderline, R5 weak accept. Overall: reject/encourage resubmission for full algorithm track. The single highest-impact change is **a validated action-selection method with positive utility at the same resource budget on new locked streams**, not another dashboard, explanation visualization or large unstructured sweep. If superiority remains unsupported after a fair attempt, pursue an empirical study about why forecasting is not enough; do not conceal failures.

## 3. Proposed focused research direction (not implemented)

Working title if supported: **DriftGuard: Uncertainty-Aware Action-Benefit Estimation for Resource-Constrained Model Adaptation with Delayed Feedback**. Keep the current empirical title until evidence supports the new claims. One contribution, not a collection of loosely related modules.

### 3.1 Mathematical specification

At the end of block t, features through t and labels with release timestamp <= t are available. Let I_t be that information set, h_t the actually deployed incumbent, and A_t the feasible action set {retain, one incremental update, full recent-window refit}. Optionally test a cheap recalibration action as exploratory; do not expand the primary set without rationale.

For action a, construct h_t^a from I_t only. Define a fixed-horizon counterfactual under an explicit no-further-adaptation convention:

`Delta_H(t,a) = sum_{k=1..H} gamma^(k-1) * [L(h_t, B_(t+k)) - L(h_t^a, B_(t+k))]`.

Retain has Delta = 0. L is per-record classification loss, with mistake count (or consistently normalized error rate) as the primary objective. Choose H and gamma on development only; use H = 1, 4, 8 as initial sensitivity candidates. Loss on a future block is a retrospective label, never a feature. A benefit target becomes trainable only when every required label arrives. Under fixed historical input/label replays, this measures prediction benefit, not downstream changes to user behavior or data generation. Long-horizon realized policy utility differs because subsequent actions alter the incumbent; evaluate entire trajectories separately.

Learn action-conditional mean benefit `mu_t(a)` and conservative lower bound `LCB_t(a)` using historical reachable states and delayed outcomes. Define cost `c_t(a)` to include all work spent for the decision, including any candidate created but rejected, and any monitoring overhead. A simple candidate controller:

`a_t = argmax_{a feasible} [LCB_t(a) - lambda_t * estimated_cost_t(a)]`.

Default retain if all feasible scores are nonpositive. Update the cost multiplier using past resource use and prespecified budget pacing. Do not assume the lower bound is valid under arbitrary drift. When uncertainty is unsupported or miscalibrated, use a prevalidated baseline mode; evaluate fallback switches as actions and account for costs. A periodic fallback must still obey the same budget.

**Key design constraint:** if estimating a candidate's benefit requires fitting it, charge the cost before evaluating/rejecting it. Prefer cheap state-based predictions before committing expensive training. If speculative candidate evaluation is used, declare it as its own budgeted action.

### 3.2 Minimum viable novel method

Start with regularized action-specific linear/ridge heads or a small gradient-boosted estimator; do not introduce deep RL merely for novelty. Compare a common-feature point estimate, robust uncertainty gate, and baseline-fallback variant. Inputs: current feature drift and uncertainty (optional), live delayed loss, live model age, recent class mix and label availability, history of adaptation rewards, remaining budget, action cost estimate. Frozen-shadow forecast is optional and explicitly ablated. No future actual loss, target prevalence, test totals or final model state enters a feature vector.

Development examples: roll out multiple predeclared policies (periodic, incremental, retain-heavy, random exploration) in development periods; for each saved state, generate feasible actions from the same historical prefix and score future blocks offline. Split training/validation temporally with sufficient embargo for overlapping reward horizons and delays; group by source trajectory when cross-validating. Fit benefit heads and residual uncertainty only on those partitions. At test, freeze hyperparameters; if online updates are enabled, use only arrived action rewards and the declared online rule. Never refit after looking at locked test metrics.

Uncertainty candidates: block-aware residual quantiles, small ensembles trained on temporal blocks, or a conservative empirical-Bernstein-style bound under explicitly justified bounded/stationary assumptions. Compare against point estimates and a simple fixed margin. Track coverage, interval width, sign prediction, abstention, regret and calibration by shift type. Exchangeability-dependent conformal coverage cannot be advertised unconditionally on a drifting stream.

### 3.3 Theory work with honest scope

1. **Risk–benefit separation:** prove by constructing two possible future outcomes with identical frozen breach status but opposite relative candidate utility. Explain that a breach forecast alone cannot identify utility absent structural assumptions. Check whether related impossibility arguments exist before claiming novelty.
2. **Feasibility invariant:** if budget starts at B, costs are nonnegative deterministic or verified upper bounds, and each action plus unavoidable monitoring is admitted only when its bound fits the remaining budget, cumulative charged cost <= B follows by induction. Handle failed work and reserved inference costs. This is a simple property, not a strong novelty claim.
3. **Conditional benefit guarantee:** if simultaneous lower bounds are valid for feasible actions at the stated confidence level, selecting an action with LCB > cost-weighted threshold implies nonnegative net utility on that event. State how such bounds are obtained and when they fail. Do not claim distribution-free guarantees or dynamic regret under arbitrary conditional drift.
4. Stretch: derive a dynamic-regret or competitive bound only with a clearly defined comparator, variation/feedback assumptions, known/unknown costs and proof. If no proof, remove the theorem claim and retain a sound empirical contribution.

## 4. Experimental protocol — implementation-ready

### 4.1 Data and frozen evaluation partitions

Existing Electricity (lagged no-price primary and lagged price sensitivity), Weather, Occupancy and Bike Sharing are development/exploratory for the next revision. Bike Sharing remains locked only relative to the **previous** method and may not become a new confirmation set. Keep its failed endpoint immutable.

Target 8–12 credible public histories total, with at least 3 genuinely uninspected histories for the new confirmation if feasible. Candidate additions (not yet acquired or approved): Airlines stream, SEA is synthetic not real, Electricity variants are not new independent streams, temporally ordered insect sensor streams, chronological gas-sensor drift data, network intrusion streams with timestamps, and software-defect streams with documented label delays. Select by relevance, licensing, source authenticity, chronological records, causal feature availability and adequate class support; do not choose based on test performance. Do not falsely count multiple variants or slices of a single source as independent populations. Verify actual datasets and download URLs in a manifest before implementation. If chronological order cannot be established, exclude from the primary temporal benchmark and document why.

Use separate development and confirmation partitions and at least one independent learner family. For each data source record URL, license, byte hash, row count, timestamps, label semantics, feature-release assumptions, label availability, missing-data policy, preprocessing fit boundaries, exclusions and class proportions by split. If a locked test is accessible publicly, enforce procedural blinding by having a collaborator hold outcome summaries or use a one-shot script; a local commit is not external preregistration. Hash the protocol, source, data and container image before the first run.

Synthetic mechanisms: stationary, benign covariate shift, harmful covariate-plus-conditional shift, pure conditional drift, abrupt, gradual, recurring and mixed/irregular drift. Vary severity, speed, prevalence, noise and delay. Use a pilot on development seeds; choose independent seeds and sample size based on variance and compute before confirmation. Suggested starting point: 30 development and 50 new paired seeds per mechanism, with explicit resource and precision rationale. Include unseen regime parameters, not merely new random draws. Preserve null and negative results.

### 4.2 Information clock and test harness

At t: ingest features, release only labels with arrival <= t, score previously issued predictions whose labels arrive, update monitoring state, choose feasible action, fit from arrived data, deploy for the next block or later if latency requires, predict next examples before their labels. For variable delays, use per-record release times; never use block index as a substitute when individual labels arrive differently. For missing labels, prespecify censoring and scoring availability; do not silently impute future truth.

Tests: perturb unavailable labels and future features and compare all past action/prediction outputs; assert exact split membership and no target-derived features; assert model version used for each prediction; assert candidate fit cutoff and reward-release cutoff; assert no negative resource ledger; assert reproducible seeded randomness; verify single-class and missing-label behavior; assert identical scored examples; check future-label tests for every baseline, not just DriftGuard. Boundary embargo >= max reward horizon plus feedback delay where appropriate. Keep causal prediction assertions separate from predictive efficacy.

### 4.3 Comparator matrix

| Comparator | Purpose | Required parity |
|---|---|---|
| Frozen / retain | No-update anchor | Same initial model |
| Periodic full fit | Main strong simple baseline | Validation-selected phase/frequency/window; same budget |
| Random budgeted updates | Timing sanity check | Fixed seeds and feasible schedule |
| Delayed live error / F1 threshold | Cheap feedback baseline | Same label delays and validation budget |
| OnlineSGD / incremental learner | Cheap adaptation | Same learner initialization where applicable and hyperparameter search |
| ADWIN/DDM-triggered adaptation | Detector-based reactive strategy | Same arrived per-example loss or clearly defined input; tune on validation |
| Adaptive Random Forest / Hoeffding adaptive tree | Strong nonlinear stream baseline | Official/pinned implementation; report different model capacity and costs |
| RCCDA and RCCDA-cap | Closest resource-constrained prior | Reproduce original setting separately where feasible; explicitly label adapted variant and deviations |
| Proactive published method | Closest proactive prior | Faithful code or documented reimplementation; validate against reported setting |
| Simple action-benefit point gate | Isolate uncertainty contribution | Same feature set and cost gate |
| GuardedHybrid historical | Retain failure baseline | Exact prior protocol and code |
| Hindsight oracle (optional) | Upper bound/diagnostic only | Same feasible budget and horizon, never a deployable comparator |

For each baseline log paper version, source commit, modifications, training model, search space, number of validation evaluations, label access, latency, cost definitions, and reproduction discrepancy. Do not claim a faithful reproduction for RCCDA-cap; original PACS/neural setup differs. All methods get comparable tuning effort, not necessarily identical hyperparameters. Use a validation-selected baseline portfolio as a practical strong comparator (not the oracle minimum over test methods). Report all baselines as secondary contrasts. Where an original algorithm violates the information clock, implement a declared adaptation and separately report original-protocol reproduction if possible.

### 4.4 Budget experiment design

- Primary resource budget: a fixed deterministic work budget (e.g. model-specific training/monitoring operations with validated accounting) or measured wall/CPU cap with a conservative reservation and explicit overshoot protocol. Select before holdout. Count monitoring and serving if policy-dependent. For CPU-based hard guarantees, use measured charges plus safe reservations or explicitly report observed violations; an estimated fit duration is not a guarantee.
- Secondary: update opportunities (5%, 12.5%, 25%, 50%), zero/full controls, training rows, gradient operations, CPU and p95 wall time. Match resources by tuning each comparator's budget on development and evaluating the resulting configuration, not by interpolating a favorable test result.
- Report initial common costs and policy-specific setup/validation, online monitoring, candidate generation/selection, accepted and failed updates, inference, preprocessing, I/O if included, memory, and budget unused. Show full error–resource frontier and break-even costs with plausible cost scales but no real savings claim.
- Compare known-horizon exact quotas with unknown-horizon token-bucket budgets; no forced waste in the primary resource objective. Latency is a separate constraint; if adaptation misses the deadline, continue serving the incumbent and charge spent work.
- Fixed hardware, software, threads, CPU affinity where available, cold/warm behavior, randomized method order, 5–10 timing repetitions as a proposed default. Report median, IQR, p95 and process isolation. Repeated timing runs are not independent accuracy samples.

### 4.5 Prespecified metrics and statistical gates

Primary candidate endpoint: paired relative reduction in total prediction mistakes versus the validation-selected feasible strong baseline at a single fixed resource budget and delay, aggregated equally across independent test streams (define baseline error zero handling and exact estimand before lock). Consider a prespecified practically meaningful reduction of 3–5% as a development target, not a proven effect or universal requirement. Predefine a safety/noninferiority margin on per-stream degradation (e.g. 5% relative error, justified by domain) and report worst-stream effects. Choose the actual margin, budget, alpha, power and sample size using pilot evidence **before** looking at confirmation data.

Recommended superiority gate: positive primary mean effect, paired uncertainty interval excluding zero using justified independent units, no budget violation, and no unacceptable prespecified deterioration. With few independent streams, inference may be underpowered; report uncertainty and do not use repeated decisions to manufacture significance. Use paired stream-level bootstrap or appropriate permutation/sign methods when assumptions and sample size permit; temporal block bootstrap within stream as separate descriptive uncertainty. For simulations, use independent paired seeds as clusters, with regime-aware aggregation. Report block length sensitivity, effect sizes, uncertainty and Holm adjustment for planned secondary comparisons. Avoid cherry-picking budgets, delays or models. A failed gate is a result, not permission to repeat the holdout until it passes.

Secondary endpoints: pooled macro/positive F1 with explicit zero denominator handling; balanced accuracy, log loss, AUROC/AP and Brier/log loss for event forecasts; skill relative to prevalence/delayed-loss baselines; action-benefit MAE, sign accuracy, rank correlation, calibration and interval coverage/width; false intervention and missed useful intervention; delayed regret relative to feasible comparator; prediction latency, training work, CPU, memory, deadline misses and budget compliance. Document undefined metrics, eligible examples and class support. Do not conflate F1 target breaches with mistake-count intervention utility.

### 4.6 Experiment registry

| ID | Experiment | Primary question / output |
|---|---|---|
| E00 | Reproduce previous evidence | Pinned historical ledger and negative outcome match |
| E01 | Causal and resource unit tests | No future access, valid costs, consistent scores |
| E02 | Failure diagnosis | Bike Sharing / Occupancy / Electricity: age, class support, validation-to-test transfer, candidate sign and cost |
| E03 | Action-benefit estimation | Held-out development MAE, ranking, sign, coverage at H=1/4/8 |
| E04 | Controlled drift | Paired results across mechanisms and independent seeds; stationary null |
| E05 | Budgeted comparison | Matched-resource errors, F1 and cost; all strong baselines |
| E06 | Ablations | Point vs uncertainty; frozen vs live; no explanation; no history; no cost gate; no fallback; simple fixed-margin gate |
| E07 | Stress and sensitivity | Delay 1/2/4 and variable; missing 10–50% labels as candidate grid; noise; imbalance; block size 16/32/64; horizon and tolerance |
| E08 | Learner generalization | Logistic + at least one nonlinear or adaptive tree family, same resource constraints |
| E09 | Independent locked confirmation | One-shot untouched datasets and simulation seeds; primary endpoint and all failures |
| E10 | Full pipeline timing | Isolated repeats, stage breakdown, latency/memory, Pareto and amortization |
| E11 | Independent reproduction | Clean machine, output hash/tolerance and paper/table cross-check |

Core factorial work should prioritize E01–E05; do not exhaustively cross every stress factor. Predefine a small primary matrix and label larger sweeps exploratory. For each experiment specify config, seed list, expected output schema, acceptance condition and failure handling in machine-readable form.

## 5. Engineering roadmap and Codex execution contract

Use the existing repository. Proposed paths below are new implementation targets, not claims about current files. Keep the existing `revision/` historical evidence and named/blind packages intact. Never overwrite previous results. Create a new versioned directory or branch and integrate only after regression checks and evidence review. Do not make a private repository or manuscript public.

### 5.1 Suggested repository structure

```text
revision/
  SUBMISSION_EVIDENCE.md                 # append factual, verified progress
  nextgen/
    README.md                           # install, run, reproduce
    protocol.yaml                       # development protocol and locked evaluation
    data_manifest.json                  # sources, checksums, licenses, split boundaries
    configs/                            # per-experiment versioned configs
    clock.py                            # information set and delayed feedback
    actions.py                          # retain / SGD / full fit action semantics
    benefit.py                          # counterfactual targets and action heads
    uncertainty.py                      # uncertainty models and fallback
    budget.py                           # resource accounting and admission control
    policies.py                         # proposed and simple baseline policies
    comparators.py                      # pinned published adaptations
    replay.py                           # common chronological evaluation engine
    datasets.py                         # feature and timestamp validation
    experiments.py                     # experiment driver
    statistics.py                       # paired inference and effect summaries
    audit.py                            # ledger, resource, split and metric invariants
    report.py                           # generated tables/figures/claim register
    tests/                              # clock, action, budget, metrics, reproducibility
    results/<protocol-hash>/<run-id>/    # immutable artifacts or external artifact refs
  paper/                                # final revised named/blind LaTeX source
.github/workflows/
  driftguard-nextgen-ci.yml
  driftguard-nextgen-development.yml
  driftguard-nextgen-locked.yml
  driftguard-nextgen-package.yml
```

Use existing reusable implementations rather than duplicating functioning code; inspect repository conventions before creating these names. Prefer modular Python with explicit configuration and deterministic test fixtures. Record code SHA and dependency lock including transitive versions, hardware and runner identity. Do not commit downloaded data with uncertain redistribution rights or credentials. Store large ledgers as checksummed artifacts with durable reviewer-access plan.

### 5.2 Ledger schema (minimum)

Each record should identify protocol hash, code SHA, run ID, data hash, dataset, split, origin, seed, policy, model family, budget regime, feedback regime, decision time, target time, last arrived label time, incumbent version, action scores, predicted benefit and bounds per action, action chosen, fallback reason, requested/attempted/accepted update, candidate IDs and fit cutoffs, rows processed, gradient steps, full fits, resource estimated/reserved/charged/remaining, measured stage CPU/wall time, deployment-ready time, prediction IDs, outcomes and scoring eligibility. Store outcome fields separately or prevent them from entering online feature objects. For comparisons, join on stable sample IDs, not row position alone.

Resource audits must independently recompute cumulative sums, validate nonnegative resource state, distinguish failed attempts from zero-cost no-ops, reconcile candidate fits with timing, verify forecast and reward arrival, and recompute all table metrics. Timing variations may prevent bit-identical CPU values; predictions and work counts should match with fixed seeds and deterministic algorithms, or documented tolerance if not deterministic.

### 5.3 Phases, deliverables and exit gates

| Phase | Implementation tasks | Required artifacts | Exit gate |
|---|---|---|---|
| A: Archive and diagnosis | Pin old commits/run artifacts, reproduce primary table, analyze candidate failures | `historical_audit.json`, `failure_analysis.md`, plots by model age/support/delay | Old results preserved; discrepancies explained |
| B: Scientific design | Formal action targets, resource definitions, prior-art matrix, hypotheses | `method_spec.md`, `literature_matrix.md`, development protocol | No unsubstantiated novelty or causal claims |
| C: Core implementation | Clock, actions, benefit, uncertainty, budget, replay and tests | Tested modules, unit test logs, schema | All causal/resource invariants pass |
| D: Development comparison | E02–E08 on known histories and development seeds; diagnose before expanding | All configs, ledgers, paired effects, cost frontiers and ablation reports | Decide whether evidence merits algorithm-track confirmation; freeze only one primary version |
| E: Lock | Freeze algorithm SHA, datasets, budgets, margins, baseline search and analysis | `LOCKED_PROTOCOL.md`, signed/hashed manifest, sealed results workflow | No confirmation metric exposed before lock |
| F: Confirmation | E09 and planned E10, preserve every outcome | Immutable logs, raw ledger, summaries, audit report | Evaluate prespecified success; do not retune on holdout |
| G: Manuscript | Generated tables, honest abstract/conclusions, complete supplement | Named and anonymous PDF/source, claim register | All numeric claims linked; venue format and anonymity checked |
| H: Reproduction and submission | External reproduction, author approvals, final checklist | Reproduction report, venue checklist, release SHA | Human approval and target-specific submission decision |

If phase D fails, diagnose on development, simplify or reframe. If phase F fails, publish negative findings if suitable or start a new explicitly exploratory cycle and use fresh holdouts. Never describe a scientifically unsuccessful phase as a completed success just because the workflow ran.

### 5.4 Minimum CI and reproducibility tests

- Fast tests on every commit: label-delay and future perturbation invariants, budget admission and failure accounting, retain equivalence, deterministic mock stream, dataset schema, metric hand calculations, one-class fallback, scoring alignment, timing stage accounting, config validation.
- Development workflow: full matrix on development data only; logs show all attempted conditions; upload artifact even for failed audit where safe; no test-dependent config edits.
- Locked workflow: refuse to run if protocol hash, source SHA, dataset hashes or comparator settings do not match locked manifest. Record any repeated invocation as replication; do not select best repetition. Separate artifact access from development when feasible.
- Package workflow: use immutable run IDs and hashes, regenerate all tables/figures, check exact numeric consistency, build named and blind PDFs twice as needed, check references and overflow, and output a human visual-review checklist. Never make a successful unit test the sole criterion for submission readiness.

### 5.5 Codex kickoff prompt (copy exactly or adapt only with recorded changes)

```text
You are the research-engineering agent for RITHVIKDARISI/DRIFTGUARD.
Read DriftGuard_Top_Conference_Master_Revision_Plan.md in full and inspect
main, the latest revision/README.md, SUBMISSION_EVIDENCE.md, existing
experiment code, manuscript source, and GitHub Actions artifacts.

Work in a versioned revision, preserving historical negative results.
First verify current HEAD and inspect whether any planned work is already
implemented. Do not duplicate or overwrite results. Record divergences.

The locked Bike Sharing comparison failed (GuardedHybrid 2167 errors,
Periodic 1870, OnlineSGD 2948 at 26 opportunities). Preserve it explicitly.
It is now development evidence for any changed algorithm, not a new holdout.

Implement phases A through H in order, using the acceptance gates and
experiment registry. Prioritize action-specific benefit estimation,
causal delayed rewards, full resource accounting and fair comparisons.
Use simple, testable models before adding complexity. All candidate work,
including rejected or failed fits, must be charged. All methods must use
identical scored examples and equivalent information timing.

Do not inspect new confirmatory outcomes until method, baselines, data,
budgets, endpoints, analysis, and code hashes are frozen. Preserve all
results, including failure. Never fabricate data, metrics, p-values,
proofs, citations, reviews, similarity scores or author consent. If a gate
fails, report why and distinguish exploratory work from confirmation.

Run tests and real experiments; verify successful workflows and read
actual outputs, not just status badges. Generate tables and figures from
immutable ledgers. Update the evidence register with exact commit and run
IDs, checksums, verified outcomes, and unresolved blockers. Build both
named and blind papers, audit claims, and leave venue and authorship
approval to the authors. Do not submit or publish without authorization.

For every phase provide: files changed, commands, test counts, experiment
outputs, audit results, failed checks, and a truthful next decision.
Completion means the evidence and gates are met or a justified negative
study is documented; it does not mean assigning every category 10/10.
```

## 6. Manuscript revision map — exact sections and required changes

| Manuscript area | Current concern | Revision required |
|---|---|---|
| Title | Empirical title accurate, algorithm claim premature | Retain current title until superiority supported; proposed action-benefit title only if justified |
| Abstract | Initial three-stream evidence; locked failure not included in opening | State four-stream history and locked failure, main new contribution, primary budget/endpoint, actual effect and uncertainty; no universal superiority |
| Introduction | Broad problem and existing research questions | State risk–benefit gap, why update allocation matters, 3 precise contributions, clear distinction from prior work |
| Related work | Prior resource-aware and proactive work recognized but incomplete differential comparison | Add literature matrix, original RCCDA versus adaptation, delayed feedback, prequential evaluation, performance estimation, active model selection and uncertainty literature |
| Observation clock | Block-based fixed delay; record lag not actual feature release | Add feature/label/deployment clocks, formal information set, timing figure, verified assumptions and variable-delay extension |
| Forecast methodology | Frozen F1 target can be noisy, not deployed utility | Auxiliary forecast, live-state and action benefit, baseline and EDS ablation, target definition and horizon sensitivity |
| Benefit/controller | One-step ridge, known horizon forced quota | Action-conditioned multi-step targets, uncertainty, costs, anytime resource gate, explicit fallback and admission pseudocode |
| Theory | Informal nonidentification example | Formal proposition, assumptions and proof; feasibility and conditional uncertainty statement; no speculative guarantee |
| Datasets | Few histories, weak physical timing evidence | Data table, causal provenance, independent source definition, new locked data, class counts, chronology and exclusions |
| Experimental design | Equal opportunities not compute; exploratory changes | Primary resource-matched protocol, independent confirmation, baseline tuning parity, prespecified inference and failure rules |
| Results | New failure not integrated into prior abstract; conditional includes | Lead with primary result, all datasets, cost frontier, paired intervals, holdout result (including negative), calibration, ablation and failure analysis |
| Discussion | Risk vs benefit distinction promising but explanatory evidence incomplete | Explain when each strategy works, why failures happen, uncertainty and computational trade-offs; distinguish evidence from hypotheses |
| Limitations | Single histories, logistic, no deployment evidence | Explicit distribution shift and identification limits, feature timing, costs, sample size, transfer and local holdout locking |
| Conclusion | Empirical conclusion is justified | Only claim supported findings; describe negative results and conditional scope |
| References | Need metadata check | Author names, venue, year, DOI, links, citation context; mark preprints as such; no invented bibliography |
| Supplement | Raw logs and prior artifacts scattered | Full configurations, proofs, hyperparameters, dataset hashes, all outcomes, statistical methods, reproducibility and compute environment |

### 6.1 Required tables and figures

1. Timing diagram: feature observation, label release, decision, candidate training, model deployment, prediction and reward availability.
2. Related-work assumption matrix: target, action space, delays, resource model, uncertainty, guarantee and evaluation.
3. Dataset/protocol table: independent histories, time span, positive counts, split boundaries and label delays.
4. Main resource-matched comparison: all methods, budget adherence, error/F1 and paired effects; clearly mark primary endpoint.
5. Accuracy–resource Pareto curves per stream, with CPU and deterministic work budgets distinguished.
6. Action-benefit calibration and selective decision plots; report sample counts and uncertainty widths.
7. Ablation table with incremental contribution and cost of each component.
8. Failure-case figure (including previous Bike Sharing failure) with validation/test class support and benefit error, not cherry-picked favorable windows.
9. Robustness heatmap or small multiples across delays and drift regimes, using consistent scales and marked undefined cells.
10. Reproduction and runtime table, stage costs, memory limitations, median/tail metrics and artifact links.

Keep the primary paper focused; move exhaustive sweeps and secondary plots to supplement within venue rules. All figures need readable legends, units, colorblind-safe encodings, and exact data provenance. Generate directly from audited result files.

### 6.2 Claim-to-evidence register

For each quantitative or scientific claim, create an entry containing `claim_id`, manuscript location, exact wording, result path, run ID, code/protocol SHA, metric definition, independent sample unit, uncertainty, verification status and limitation. Examples:

| Claim | Status at reviewed snapshot | Allowed wording |
|---|---|---|
| Locked workflow ran successfully | Verified from job logs | Completed evaluation and causal self-tests |
| GuardedHybrid beats both primary baselines on Bike Sharing | Refuted | Beat OnlineSGD but lost to Periodic; locked criterion failed |
| Budgeted policies universally improve prediction | Unsupported | Performance varies by stream and baseline |
| Equal opportunity implies equal compute | False | Opportunity count matched; work and CPU differ |
| Resource savings in production | Unsupported | Measured local replay costs only |
| Forecasting deterioration equals forecasting benefit | False in general | Distinct estimands; illustrate with counterexample |
| New controller is 9/10 or accepted | Not evidence | No score or acceptance guarantee |

## 7. Literature and novelty verification plan

The following are credible starting references. First five entries were verified against authoritative landing pages in this review; other linked entries are useful repository references or follow-up verification targets, not a completed systematic review. Read full papers and verify implementation assumptions before claiming comparisons. Audit full metadata and original code licenses before citation or redistribution.

| Reference | Why it matters | Required action |
|---|---|---|
| Piaseczny et al., RCCDA, NeurIPS 2025 — [official proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d1b6d954a204267fd334cbaf9cd4af-Abstract-Conference.html) | Closest budgeted adaptive-update work | Compare exact resource assumptions, feedback, objective, theory and code; distinguish RCCDA-cap |
| Guerrero Cano, Aguiar and Cano, Anticipating to Change — [publisher](https://doi.org/10.1007/s10994-025-06945-4) | Proactive adaptation prior art | Identify forecasting/adaptation differences; verify original benchmark design and version year |
| Garg et al., Leveraging Unlabeled Data to Predict Out-of-Distribution Performance, ICLR 2022 — [research page](https://research.google/pubs/leveraging-unlabeled-data-to-predict-out-of-distribution-performance/) | Performance estimation already exists | Compare confidence-based estimates and shift assumptions; avoid label-free first claims |
| Joulani, György and Szepesvári, Online Learning under Delayed Feedback, ICML 2013 — [PMLR](https://proceedings.mlr.press/v28/joulani13.html) | Delayed-feedback theory | Define reward timing and feasible comparator; verify assumptions of any regret claim |
| Gama, Sebastião and Rodrigues, On Evaluating Stream Learning Algorithms, Machine Learning 2013 — [DOI](https://doi.org/10.1007/s10994-012-5320-9) | Prequential evaluation | Formalize prediction-before-label evaluation and temporal uncertainty |
| Gomes et al., Adaptive Random Forests for Evolving Data Stream Classification, Machine Learning 2017 — [institutional record](https://researchcommons.waikato.ac.nz/items/d3221dd8-3611-4e0e-8873-2a2b941bda73) | Strong nonlinear adaptation baseline | Pin implementation and validate online update semantics |
| Žliobaitė et al., Towards Cost-Sensitive Adaptation, Neurocomputing 2015 — [DOI](https://doi.org/10.1016/j.neucom.2014.05.084) | Adaptation as investment is not new | Verify cost assumptions and compare objective |
| Gama et al., A Survey on Concept Drift Adaptation, ACM CSUR 2014 — [DOI](https://doi.org/10.1145/2523813) | Taxonomy and historical foundations | Use precise terminology and distinguish types of drift |
| Kolter and Maloof, Dynamic Weighted Majority, JMLR 2007 — [article](https://jmlr.org/papers/v8/kolter07a.html) | Adaptive ensembles and performance-based selection | Distinguish model-selection novelty |
| Zhao and Shen, Proactive Model Adaptation Against Concept Drift for Online Time Series Forecasting — [preprint](https://arxiv.org/abs/2412.08435) | Proactive forecasting adaptation | Confirm final proceedings metadata and task differences |
| Mougan and Nielsen, Monitoring Model Deterioration with Explainable Uncertainty Estimation, AAAI 2023 — [DOI](https://doi.org/10.1609/aaai.v37i12.26755) | Explanation-based monitoring and uncertainty | Position EDS incrementally rather than as first explanation drift |

Search further for delayed contextual bandits with resource constraints, bandits with knapsacks, online model selection, cost-aware retraining, multi-step value estimation, uncertainty under distribution shift, adaptive conformal prediction and safe policy improvement. Use backward and forward citation chaining on RCCDA and proactive adaptation. Record search date, database, exact query, inclusion/exclusion decisions, DOI, paper status and code availability. A literature matrix must identify what the proposed method actually does differently, whether prior methods can be adapted to the same setting, and which evidence isolates that difference. No blanket novelty claim without this work.

## 8. Acceptance-readiness gates and submission decision

These are internal evidence targets, not official conference acceptance rules. The objective is defensible research, not numerical score inflation.

| Gate | Mandatory evidence | Current status |
|---|---|---|
| G1 Scientific question | Formal risk/benefit distinction, action targets, clear claims | Partial |
| G2 Novelty | Verified prior-art comparison; demonstrably distinct contribution | Open |
| G3 Causal correctness | All methods pass delayed-label, boundary and target-leakage tests | Existing tests passed; new method untested |
| G4 Resource parity | Same primary resource cap, all costs charged, no unreported violations | Open |
| G5 Efficacy | Prespecified positive held-out effect and uncertainty, acceptable downside | Failed for previous locked algorithm |
| G6 Confirmation | Frozen new protocol and genuinely untouched histories/seeds | Open |
| G7 Robustness | Null controls, realistic shift/delay sensitivity, learner diversity | Partial |
| G8 Statistics | Independent units, justified intervals, prespecified primary analysis | Partial |
| G9 Theory | Verified proof if claimed; otherwise accurately scoped empirical paper | Partial |
| G10 Artifact | Immutable ledgers, CI, clean external reproduction, documented licensing | Partial |
| G11 Manuscript | Final extended PDF built and visually checked; no unresolved contradictions | Open |
| G12 Author/venue compliance | Current venue rules, author approval, disclosure and reviewer-access checks | Open |

**Algorithm-track go:** G1–G12 closed, with efficacy and confirmation earned. A theorem is not mandatory for every conference but any theorem claimed must be valid. **Empirical-study go:** if algorithm efficacy is negative, consider a suitable empirical or negative-results track only when the research question, rigorous protocol, credible breadth, failure analysis and useful conclusions justify it; explicitly drop superior-algorithm claims. **No-go:** unresolved leakage, resource mismatch, missing evidence, unsupported novelty/guarantee, or unresolved publication/author requirements. Never use a successful build as evidence of acceptance readiness by itself.

### Conference targeting (fit only; deadlines and rules not verified here)

- KDD / ICDM / ECML PKDD: natural fit for data-stream mining and empirical adaptation; strong comparative evidence and novelty necessary.
- NeurIPS / ICML / AAAI: ambitious targets for a genuine methodological or theoretical advance, with convincing experiments; not currently full-paper ready.
- IEEE Big Data or a relevant workshop: consider the honest empirical-study framing if appropriate to scope and current CFP; verify archival status, format, review policy, and indexing independently.

Do not select a conference merely because it is labeled international, promises fast acceptance or claims indexing. Verify official conference page, organizer, track, deadline/time zone, page limits, double-blind rules, artifact requirements, publication fees and presentation mode before submission. No venue or acceptance probability is asserted by this review.

## 9. Master tracking checklist

Update checkboxes only after reviewing corresponding evidence; attach commit/run/claim IDs next to each completed item. This file is the plan, not a statement that unchecked work has been implemented.

### P0 — highest priority

- [ ] Archive previous budget, incremental and locked evidence, and retain negative results.
- [ ] Verify current SHA and reconcile evidence-register timestamps.
- [ ] Diagnose Bike Sharing and Occupancy failures with development-only analysis.
- [ ] Complete prior-art and novelty matrix; define a focused new contribution.
- [ ] Formalize live-state, action-specific, delayed multi-horizon utility.
- [ ] Implement benefit targets, uncertainty, fallback and resource gate.
- [ ] Add unit and integration tests for causal information and charged resources.
- [ ] Compare credible baselines under same resource cap and tuning protocol.
- [ ] Run development diagnostics, ablations and stationary/conditional controls.
- [ ] Freeze new data, seeds, primary budget/endpoint, margins and analysis before results.
- [ ] Execute one-shot locked confirmation, verify logs and retain all outcomes.
- [ ] Decide algorithm vs empirical framing from verified evidence; do not force a positive result.

### P1 — scientific and engineering depth

- [ ] Expand independent benchmark histories with verified chronology and licenses.
- [ ] Add nonlinear/incremental learner family and faithful published baseline where feasible.
- [ ] Complete conditional theory/proof and review assumptions, or remove unsupported claims.
- [ ] Evaluate benefit calibration, coverage, abstention and worst-stream harm.
- [ ] Test variable/missing labels, class imbalance, noise and drift mechanisms.
- [ ] Measure full local resource cost, isolated timing repeats and latency constraints.
- [ ] Complete paired stream/seed analysis and multiplicity-aware secondary summaries.
- [ ] Generate all figures, tables and supplementary ledgers from audited outputs.

### P2 — submission and reproducibility

- [ ] Verify all bibliography metadata and substantive claims.
- [ ] Build final named and blind manuscripts from pinned evidence.
- [ ] Visually review all PDF pages, figures, citations and page limits.
- [ ] Complete independent clean-environment reproduction or document unavailable external reproduction.
- [ ] Prepare stable reviewer-access artifact, data license notices and reproducibility instructions.
- [ ] Confirm author order, affiliations, corresponding author, consent and required disclosures.
- [ ] Verify target venue, track, current submission rules and anonymization.
- [ ] Obtain final author approval before submitting; no automatic submission.

## 10. Final guidance to the authors

The strongest improvement is not another complicated detector. It is a well-defined action-benefit estimator and a fair resource-constrained evaluation in which the method can genuinely outperform a competitive, inexpensive alternative, or reveal precisely why it cannot. Preserve the current protocol strengths and negative results. The failed locked endpoint is the most important scientific fact to act on. The roadmap above is intentionally ordered so that method and evidence, rather than manuscript polish or desired reviewer scores, determine the final paper.

**Review limitations and choices:** This panel is simulated. The review used the pinned repository text and actual locked-run logs but did not independently rerun experiments, inspect every raw ledger record, reproduce prior methods, or visually verify the latest extended PDF. Suggested dataset counts, methods, names, thresholds and implementation paths are proposed defaults to be validated on development data and frozen before confirmation. The report has not changed the repository or submitted the manuscript. No plan can guarantee acceptance or a 9/10 rating.
