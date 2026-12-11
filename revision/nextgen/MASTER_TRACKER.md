# Master revision execution tracker

Authoritative plan: [DriftGuard_Top_Conference_Master_Revision_Plan.md](DriftGuard_Top_Conference_Master_Revision_Plan.md). Preserve it verbatim; update this tracker with exact evidence. Base main `7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137`. Work on this versioned branch only until reviewed. No failed workflow reruns; do not trigger or merge any workflow without local equivalent preflight, checked dependency/data availability, and explicit confirmation that the run is appropriate. Do not claim a workflow can never fail. Existing main workflows target main and/or manual dispatch; branch creation does not run them.

| Phase | Status | Evidence / exit blocker |
|---|---|---|
| A | Complete (historical scope) | Five archives verified; 472630 rows audited; all four exact historical candidate replays: 3760 blocks, zero mismatches, 2768 candidate-horizon rows. Age/support/delay figures and validation-transfer diagnostics complete. See E02_PHASE_A_COMPLETE.md. |
| B | In progress | Formal estimand, scoped propositions, pilot charges/hypotheses, 15-source differential matrix. Full-text method/novelty and faithful comparator audit open. |
| C | Expanded implementation tested | Per-record variable/missing feedback, nonlinear quadratic learner, token bucket, DDM-style and RCCDA-cap; 17 unit tests and 32 RCCDA-cap causal checks. Full cost/deadline/failure audit open. |
| D | In progress (larger development evidence) | E04 full 240 histories, 80 evaluation seeds; point +3.918% vs CUSUM but higher work. E06–E08 18-condition sweep, 1088 evaluation trajectories; nominal SGD stronger; RCCDA-cap tested, original comparator audit remains. |
| E | Blocked | Freeze primary algorithm, comparator search, resource cap, data/seeds, outcomes, margins and analysis before any confirmation; never reuse prior locked Bike test. |
| F | Blocked | One-shot independent confirmation not started; 80 isolated development timing runs completed, full timing gates remain. |
| G | Not started for nextgen | Historical 11-page PDFs exist; new claims and tables require new verified evidence and visual check. |
| H | Blocked | Clean-machine independent reproduction, venue-specific rules, author approvals; no submission. |

P0: archive and current SHA checked; timestamp reconciled; historical diagnostics complete. Every remaining P0/P1/P2 checkbox in section 9 of the plan stays open until independently supported. G5 previously failed; no superiority claim. E00 reconstructs saved ledgers but does not reproduce training. E02 historical diagnosis complete across all four known histories; new development comparisons remain pending. E01/E03–E11 pending for the nextgen protocol.

Next executable work: Phase B, complete literature/method spec before implementing the new controller. Use all four verified historical streams for development; no fresh holdout exposure. For each new phase record files, commands, outputs, tests and decision; no automatic submission.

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
