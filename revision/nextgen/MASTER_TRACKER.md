# Master revision execution tracker

Authoritative plan: [DriftGuard_Top_Conference_Master_Revision_Plan.md](DriftGuard_Top_Conference_Master_Revision_Plan.md). Preserve it verbatim; update this tracker with exact evidence. Base main `7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137`. Work on this versioned branch only until reviewed. No failed workflow reruns; do not trigger or merge any workflow without local equivalent preflight, checked dependency/data availability, and explicit confirmation that the run is appropriate. Do not claim a workflow can never fail. Existing main workflows target main and/or manual dispatch; branch creation does not run them.

| Phase | Status | Evidence / exit blocker |
|---|---|---|
| A | In progress | Five archives hash/CRC verified, 472630 ledger rows audited, old primary failure reconstructed; class/age/delay diagnostics available from historical_audit.py. Three local diagnostic plots generated; Occupancy candidate replay matches all 760 blocks, 552 candidate-horizon rows. Bike/Electricity candidate validation/future transfer still pending. |
| B | Not closed | Formal live-state delayed action utility, budget definition, hypotheses, verified prior-art matrix; complete after A. |
| C | Not started | Clock/action/benefit/uncertainty/budget/replay/test implementation and passing causal/resource checks. |
| D | Not started | Development E02–E08 including strong equal-resource baselines, ablations and nonlinear learner. |
| E | Blocked | Freeze primary algorithm, comparator search, resource cap, data/seeds, outcomes, margins and analysis before any confirmation; never reuse prior locked Bike test. |
| F | Blocked | One-shot independent confirmation and full timing; preserve all results. |
| G | Not started for nextgen | Historical 11-page PDFs exist; new claims and tables require new verified evidence and visual check. |
| H | Blocked | Clean-machine independent reproduction, venue-specific rules, author approvals; no submission. |

P0: archive and current SHA checked; timestamp reconciled; diagnostics partially done. Every remaining P0/P1/P2 checkbox in section 9 of the plan stays open until independently supported. G5 previously failed; no superiority claim. E00 reconstructs saved ledgers but does not reproduce training. E02 is partial: Occupancy fixed-action counterfactual diagnosis completed; Bike Sharing and Electricity pending. E01/E03–E11 pending for the nextgen protocol.

Next executable work: run the committed hash-gated candidate_diagnosis.py on Bike Sharing and Electricity with the verified original data; preserve any mismatch, then finish Phase A gate review. See E02_OCCUPANCY.md. Complete literature/method spec before implementing the new controller. For each new phase record files, commands, outputs, tests and decision; no automatic submission.

## Immediate local continuation: exploratory E03 pilot and preliminary primitives

See [E03_PILOT.md](E03_PILOT.md). 24,936 offline counterfactual rows, 12 causal perturbation checks passed after layout correction, 10 clock/budget unit tests passed. Ridge lost to zero in every cell; validation-selected alternatives tied 16 cells and lost two, zero wins. Uncertainty calibration fails under quiet-to-shift transfer. This is nonconflicting preparation; A remains open and B/C/D are not closed. No algorithm superiority or new confirmation. The input transfer blocker persists. No workflows dispatched or retried.
