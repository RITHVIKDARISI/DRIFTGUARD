# Master revision execution tracker

Authoritative plan: [DriftGuard_Top_Conference_Master_Revision_Plan.md](DriftGuard_Top_Conference_Master_Revision_Plan.md). Preserve it verbatim; update this tracker with exact evidence. Base main `7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137`. Work on this versioned branch only until reviewed. No failed workflow reruns; do not trigger or merge any workflow without local equivalent preflight, checked dependency/data availability, and explicit confirmation that the run is appropriate. Do not claim a workflow can never fail. Existing main workflows target main and/or manual dispatch; branch creation does not run them.

| Phase | Status | Evidence / exit blocker |
|---|---|---|
| A | Complete (historical scope) | Five archives verified; 472630 rows audited; all four exact historical candidate replays: 3760 blocks, zero mismatches, 2768 candidate-horizon rows. Age/support/delay figures and validation-transfer diagnostics complete. See E02_PHASE_A_COMPLETE.md. |
| B | In progress | Formal estimand, scoped propositions, pilot charges/hypotheses, 15-source differential matrix. Full-text method/novelty and faithful comparator audit open. |
| C | Expanded implementation tested | Per-record feedback, token bucket, nonlinear learner, sparse baseline-reserved controller, DDM/RCCDA/DWM-cap; 43 unit tests, 8 raw-input boundary checks, 32 RCCDA-cap and 8 DWM-cap causal checks; identified double-normalization reruns completed; global raw-boundary review remains. Measured transaction integrated into SGD/ARF: 4/32 initial total CPU overruns, 0/16 after validation-calibrated reservation. Full accounting across all methods and external audit remain open. |
| D | In progress; efficacy not established | E04 full 240 histories, E06–E08 1088 evaluation trajectories. Corrected raw-input matched sparse ties SGD at higher work; prior -2.1953% retained. Incremental gate -8.1711%, new optimizer comparisons negative on average; practical gates fail. DWM-cap ties SGD at higher charges; official River ARF 0.27.0 executed and its documentation example reproduced; original-paper comparator replication open. |
| E | Blocked | Freeze primary algorithm, comparator search, resource cap, data/seeds, outcomes, margins and analysis before any confirmation; never reuse prior locked Bike test. |
| F | Blocked | No confirmation; previous 80 and new 80 isolated development timing runs, actual full resource accounting pending. |
| G | Not started for nextgen | Historical 11-page PDFs exist; new claims and tables require new verified evidence and visual check. |
| H | Blocked | Clean-machine independent reproduction, venue-specific rules, author approvals; no submission. |

P0: archive and current SHA checked; timestamp reconciled; historical diagnostics complete. Every remaining P0/P1/P2 checkbox in section 9 of the plan stays open until independently supported. G5 previously failed; no superiority claim. E00 reconstructs saved ledgers but does not reproduce training. E02 historical diagnosis complete across all four known histories; new development comparisons remain pending. E01/E03–E11 pending for the nextgen protocol.

Next executable work: resolve comparator fidelity/dependencies, improve scientific effectiveness on development-only data with practical benefit/downside gates, audit full resource accounting. No fresh holdout exposure until protocol lock. For each new phase record files, commands, outputs, tests and decision; no automatic submission.

## Immediate local continuation: exploratory E03 pilot and preliminary primitives

See [E03_PILOT.md](E03_PILOT.md). 24,936 offline counterfactual rows, 12 causal perturbation checks passed after layout correction, 10 clock/budget unit tests passed. Ridge lost to zero in every cell; validation-selected alternatives tied 16 cells and lost two, zero wins. Uncertainty calibration fails under quiet-to-shift transfer. This is nonconflicting preparation; A remains open and B/C/D are not closed. No algorithm superiority or new confirmation. The input transfer blocker persists. No workflows dispatched or retried.

## Exact Phase A replay completion

All four historical streams are available in the local environment, with original input bytes verified. All 3760 legacy prediction blocks and action choices exactly reproduced; 2768 fixed-horizon candidate records. Prior transfer blocker resolved. Earlier alternative JavaScript numerical mismatch and failed Electricity fit retained in the report. Phase A historical scope complete; Phase B is next. The earlier pilot's negative results remain unchanged. No new workflow launched.

## Scientific design and integrated pilot

See [method_spec.md](method_spec.md), [literature_matrix.md](literature_matrix.md), [E03_E05_MULTISTREAM.md](E03_E05_MULTISTREAM.md). Tested source and all small output tables committed. No new holdout or workflow. Do not freeze primary method; address monitoring cost/downside, test controlled drift and robustness. G2/G3/G4/G5/G6/G7 remain open for new method. No superiority claim.

## Controlled drift smoke

See [E04_CONTROLLED_DRIFT.md](E04_CONTROLLED_DRIFT.md). Full 240-history run timed out locally after generating 78,720 training rows; no full evaluation. Separate 32-history smoke completed, no independent confirmation. Mean benefit MAE 0.033577 vs zero 0.055501, point policy +2.14%, LCB −2.64%, fallback +0.24%; validation bypass selects CUSUM. One evaluation seed per mechanism cannot support confidence intervals. Retain all outputs and open gates. Next: optimize evaluation and finish multi-seed development, robustness, accounting, prior-art comparator audit.

## Implementation continuation

See [IMPLEMENTATION_EVIDENCE.md](IMPLEMENTATION_EVIDENCE.md) and results/implementation-20261211/. Six new Python files, 17 unit tests, completed 240-history E04, 18-condition stress, RCCDA-cap and 80 timing runs. All prior results retained; no algorithm superiority, actual compute parity or confirmation claim. Manuscript intentionally unchanged. Next: resolve strong comparator and real-world effectiveness, then review lock gates. No workflow dispatched.

## Sparse controller and DWM-cap continuation

See [CONTINUATION_EVIDENCE.md](CONTINUATION_EVIDENCE.md), results/continuation-20261211/. 25 tests pass, 384 matched-study records reproduced exactly excluding timing, 112 DWM study trajectories, 80 timing runs. Matched sparse -2.1953% relative error reduction; both practical validation gates reject it. Sparse median monitoring overhead 6.02% relative to SGD, median replay overhead 9.31%. DWM-cap ties SGD at higher proxy charge. River dependency unavailable because DNS/package access fails. No new holdout, workflow, paper change or protocol freeze; gates G2/G4/G5/G6/G7/G8/G10 remain open.

## Raw-input boundary correction and adaptive step study

See [RAW_BOUNDARY_EVIDENCE.md](RAW_BOUNDARY_EVIDENCE.md), results/raw-boundary-20261211/. Old outer scaling/clipping can depend on future features in early warmup; corrected raw-input logits exactly invariant in 8/8 checks. No observed old binary flips in those specific perturbations. Corrected 384 sparse trajectories and 296 incremental comparison trajectories; 40 charge-ledger sum reconciliations, 31 total unit tests, no declared cap violations. Sparse ties SGD with monitoring overhead; incremental gate loses 8.17% relative on average; both practical validation gates fail. Do not treat old real-data results as final, rerun affected methods with raw loader. No new holdout or workflow. G3/G4/G5/G6/G7/G8/G10 remain open, full implementation not complete. Manuscript unchanged.

## Official ARF and measured-resource continuation

See [ARF_RESOURCE_EVIDENCE.md](ARF_RESOURCE_EVIDENCE.md), results/arf-continuation-20261211/. Existing official upstream wheels recovered, hash verified, River 0.27.0 + Narwhals 2.28.0 installed with satisfied required dependencies. Official doc example exactly reproduced. 120 validation/40 evaluation timing runs, 16 causal checks; ARF beats SGD on all four exposed histories, 14.1268% mean relative mistake reduction at substantially greater CPU; no observed cap violation in selected repeats (not a hard cap). Separate verifier reconstructs 8 ledgers, 27200 predictions, 27200 training visits and 850 blocks. 40 unit tests pass including measured transaction failure/deadline/overrun tests, primitive not integrated. Two newly sourced short development histories, 40 validation/6 transfer trajectories, 12 causal checks; threshold gate fails practical efficacy, -0.79% mean on new histories. Original-protocol published comparison, full resource audit, scientific efficacy, independent reproduction still open. No lock, confirmation, manuscript change or new workflows. Maintain all negative results.

## Transaction resource integration and corrected reruns

See [TRANSACTION_RESOURCE_EVIDENCE.md](TRANSACTION_RESOURCE_EVIDENCE.md) and results/transaction-resource-20261211/. Four remaining identified double-scaling studies rerun: 456 comparative trajectories, 160 timing measurements. DWM ties SGD with higher charge; sparse monitor +5.40%, replay wall +4.76%, no refit efficacy. 32 initial measured replay trajectories, 4 observed tight ARF cap violations; 8 calibration and 16 improved evaluation trajectories, no observed total cap violations in improved evaluation; 1 rejected estimated update overrun. Separate ledger checker reconstructs 163200 predictions and 15492 resource events across the two evaluation studies; 43 tests pass. No hard-cap claim. Full compressed ledger archive supplied locally; exact hashes preserved in manifest, large ledgers not yet committed. G2/G3/G4/G5/G6/G7/G8/G10 remain open. No confirmation, manuscript edits or workflow triggers.

## Nonlinear residual and official HAT shadow effectiveness studies

See [HYBRID_EFFECTIVENESS_EVIDENCE.md](HYBRID_EFFECTIVENESS_EVIDENCE.md) and results/hybrid-effectiveness-20261211/. On six previously exposed development histories, 96 validation and 108 evaluation trajectories, 108 deterministic-clock causal checks, 43 regression tests passed. Separate verifier reconciles 451584 issued predictions, 451584 base training visits and 48984 resource events; one unselected HAT validation total-cap violation retained (540705 ns), none in evaluation. Six high-cap always-HAT block deadline misses retained. Residual gate best mean vs SGD +0.9919%, corresponding vs ARF -12.8273%; HAT gate best vs SGD +1.1253%, corresponding vs ARF -11.7959%. Neither meets >=3% mean and <=5% worst-history downside criterion versus best observed feasible reference. High-cap HAT hindsight block selector +7.65403% vs ARF on fixed expert traces, not an attainable policy; gate costs more than ARF. Residual oracle remains worse than ARF. G5 fails; G4 remains partial, no hard resource parity. G2/G3/G6/G7/G8/G10 open; no primary freeze or confirmation. Full compressed ledgers in local evidence package, checksum manifest in repo; durable full raw artifact packaging and clean-machine reproduction remain open. No manuscript edits or workflow triggers. Next: state-conditioned action-benefit forecast with actual measured costs and broader development histories; do not retune on exposed tails as confirmation. Preserve all negative evidence.
