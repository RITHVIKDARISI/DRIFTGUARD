# Locked additional evaluation protocol

Status: prospective protocol, fixed before inspecting Bike Sharing test outcomes.
The three previously examined streams remain exploratory. This is not a formal
external preregistration and one additional stream cannot establish universal
generalization.

## Research questions
1. Does chronological, past-only selection of full refit versus incremental
   update versus retaining the incumbent improve prediction errors at a common
   number of maintenance opportunities?
2. What work does each policy actually perform, including rejected candidates,
   monitoring and prediction overhead?
3. Does the fixed implementation transfer to a new application stream?

## New dataset and target
UCI Bike Sharing (dataset 275), official hourly file, 17,379 observations.
Sort by date and hour, require unique timestamps, log SHA-256 of source bytes.
Define high demand as total rental count >= 200 (fixed illustrative threshold,
not a published operational requirement). Exclude count, casual, registered,
record ID and date/year from features. Retain season, month, hour, holiday,
weekday, workingday, weather, temperature, apparent temperature, humidity,
wind speed, and lag all by one observed record. Missing hours are not imputed.
The replay clock counts records, not elapsed physical hours.

## Fixed test design
Use first 60% of complete 32-record blocks for development. Initial model fit,
reference, risk training, and policy validation occupy 20%, 20%, 35%, 25% of
that prefix respectively. Final 40% is a single chronological holdout. Do not
change method or threshold after inspecting holdout results; any later variant
must be labeled exploratory. All policies score identical target blocks, with
one-, two-, and four-block delayed supervision. Primary comparison is one-block
delay and floor(0.125 * eligible decisions) maintenance opportunities. Secondary
fractions 0.05, 0.25 and 0.5. Report all cases including losses.
Previously studied streams use the same split as an exploratory comparison.

## Methods and fairness
Periodic full refitting, periodic mini-batch SGD, risk-adaptive full refitting,
and GuardedHybrid. GuardedHybrid uses periodic opportunities, fits at most
one full candidate from the 32-block window ending before the latest two
available validation blocks, and forms an SGD candidate on the last block
before those validation blocks. It selects the incumbent, refit or SGD by
mean log loss on the two held-out arrived blocks; ties retain incumbent.
Full candidates with single-class windows use the same past-only minority
anchor rule. Learning rate and phase are tuned only on historical validation
data. Candidate attempts (even rejected), SGD steps, training rows and CPU
are counted. Equal opportunities do not mean equal compute or deployed updates.
The adaptive full-refit policy uses the established Full/Prior mixture and
validation-only score threshold with the common hard cap.

## Evidence
Report errors, pooled F1, actual maintenance opportunities, accepted updates,
full candidate fits, gradient steps, rows processed, monitor CPU/wall time,
adaptation CPU/wall time, prediction CPU/wall time, total per-decision
measured latency (median/p95), setup and validation costs, process peak RSS
(high-water mark, not a method-specific incremental memory measurement).
Run three repeated timing measurements in one process; wall timing is local
replay, not network/deployment or physical data latency. Retain raw ledgers.
Use paired circular block bootstrap with lengths 4/8/16 within the single
holdout; descriptive temporal intervals, not independent cross-stream tests.
Primary success criterion: GuardedHybrid fewer errors than both periodic
full-refit and SGD at the same opportunities, with uncertainty reported.
Do not claim a pass if criterion fails.

## Sources
- Piaseczny et al., RCCDA, NeurIPS 2025:
  https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d1b6d954a204267fd334cbaf9cd4af-Abstract-Conference.html
- Joulani, Gyorgy, Szepesvari, Online Learning under Delayed Feedback, ICML 2013:
  https://proceedings.mlr.press/v28/joulani13.html
- Gama, Sebastiao, Rodrigues, On evaluating stream learning algorithms, Machine Learning 2013:
  https://doi.org/10.1007/s10994-012-5320-9
- Delayed labelling evaluation for data streams:
  https://doi.org/10.1007/s10618-019-00654-y
- UCI Bike Sharing dataset:
  https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
