# Local development pilot E03 and core primitives — not a phase exit

The author requested immediate execution, without failed workflow retries. Phase A remains open because the execution environment cannot resolve the original public GitHub raw and UCI hosts; the Bike Sharing/Electricity candidate replays need hash-verified raw CSVs. This pilot uses only the already available, hash-checked historical Occupancy archive. No new holdout was exposed, no new workflow was dispatched, and no A–H exit gate was waived. The primitives are nonconflicting preparatory development, not the completed Phase C system.

## Executed commands

From revision/nextgen, use fresh output paths:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benefit_pilot.py /path/to/driftguard-confirmatory-evidence.zip /path/to/pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benefit_selection.py /path/to/pilot/counterfactuals.csv /path/to/selection 385
python -m unittest -v test_primitives
```

Python environment numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. Pilot uses the first 385 complete blocks (60% of available lagged records), past-only scaling from the first 32 blocks, fixed gradient-step logistic actions and four deterministic/seeded reachable-state policies. Train/calibration/evaluation splits respect reward arrival; fixed-action targets H=1/4/8, gamma=1, label delays 1/2/4. Initial perturbation test failed on floating-point differences ~4.4e-16 to 8.9e-16 caused by array layout; fixed by forcing contiguous layout and reran locally. All 12 policy/delay perturbation checks then passed. No GitHub failure or rerun. Generated 24,936 counterfactual rows; these overlap, come from one history, and are not independent samples. The pilot does not charge candidate costs because it is offline target generation, not an online controller.

## Results

Ridge alpha=10: zero-benefit predictor had lower MAE in all 18 action/horizon/delay configurations. Nominal empirical 90% residual coverage ranged 0.7500–0.9719, and positive lower-bound decisions caused harm in some cells (e.g. SGD, delay 4, H=8: 20/98). Do not claim reliable uncertainty. Exploratory follow-up on the same inspected history considered zero, mean, ridge alpha 10/100/1000 and histogram gradient boosting max leaves 3/7; validation and residual calibration had separate chronological partitions. Zero selected in 16/18 cells; two HGB cells both lost to zero on evaluation. No improvement in any cell. For those two HGB cells, coverage 0.6290 and 0.7079. In the 16 zero-model cells, calibration residual quantiles collapsed to a zero-width interval, with evaluation coverage as low as 0.4663. This is a failure to extrapolate from a quiet calibration period, not a valid uncertainty guarantee. Keep all metrics, do not choose a favorable seed or repeatedly tune the same tail as confirmation.

| Pilot result | Value |
|---|---|
| Development blocks | 385 |
| Counterfactual rows | 24,936 |
| Perturbation checks | 12 passed |
| Ridge vs zero | 0 wins, 0 ties, 18 losses |
| Selected estimator vs zero | 0 wins, 16 ties, 2 losses |
| Clock/budget unit tests | 10 passed, including 100 randomized budget ledgers |
| Locked tests | none |

Results SHA-256:
- pilot metrics.csv: 8e82aea5b8100c83932417e20b39c1131d9b16624a932b964d241f2b9020d89e
- pilot counterfactuals.csv: 31f95a3567ffa2df015f905366d4d04436cb1e3aac539abbc4d8247ee553711d
- selection metrics.csv: 77b8ed6ff4c863d08c74b4f549d7705d398b1449c02dd414d516c4e524be0dd8
- validation_trials.csv: fcda77c561a0fd778dff22c4756c28bdea31ad32e6d84046264403aa577bfc97

## Core primitives tested

ObservationClock separates feature availability, individual label release, missing feedback (infinite release) and reward release. WorkBudget reserves mandatory work and action bounds before admission, settles actual deterministic work within bounds, conservatively charges failed reservations and audits all events. The test suite checks missing/variable feedback, invalid clocks, future perturbation, budget denial, failed charge, zero budget, invalid reservations and random ledgers. A reservation overrun raises an exception; a caller must stop and log the actual violation, not hide it by treating the reserved bound as actual cost. The primitives are not yet integrated into a complete common replay, actual full cost measurement or fallback controller. They do not guarantee CPU/latency or arbitrary-shift safety.

## Next scientific decision

The action-specific forecast is not yet reliable. Do not freeze an algorithm or proceed to new confirmation. Finish Phase A source replays and Phase B verified literature/resource specification. Investigate development-only multi-regime evidence and non-degenerate calibration; require minimum class/reward variation and fallback to a validation-selected feasible simple baseline when uncertainty is unsupported. Integrate the clock and deterministic budget into the common replay; charge all actual candidate, monitoring, serving and failure work. Compare against strong baseline portfolios rather than declaring a zero-benefit predictor superior. No submission or visibility change.
