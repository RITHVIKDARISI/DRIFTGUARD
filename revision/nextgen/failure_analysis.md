# Phase A — archived evidence and development-only diagnosis

Date: 11 December 2026 IST. Base main: `7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137`.
No old workflow was rerun. No new holdout was examined. All five archives were downloaded from successful existing runs, matched the GitHub SHA-256 digest, and passed ZIP CRC. Audit was executed locally using the checked-in read-only script; no external rerun or training reproduction is claimed.

| Run | Artifact | SHA-256 | Audit |
|---|---:|---|---|
| [48750869021](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48750869021) | 16503149129 | 89fef057485b998640e14428c0bc1d9bf11bc17911ec146d5a15acb4177a162d | 222034 records; 2280 quota groups; 456 aggregate rows |
| [48786604349](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48786604349) | 16524262330 | 34ae3c4a53fa79f1093a87f15f2720ed9fadd99d87df4d0f21916514521f0011 | 70116 records; 720 quota groups; 144 aggregate rows |
| [48788570613](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48788570613) | 16523734776 | 64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13 | 180480 records; 576 quota groups; 576 aggregate rows |
| [48789758922](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48789758922) | 16523909216 | 03c593d41cff5134d05519f5a716aa5779a8b4c367356ba98209c3ec317cf3be | 14 ZIP members |
| [48789758922](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48789758922) | 16523979549 | 47b2a9460630f09fa0186dc861abe2063487411db675fafb7a6385e71a0d416d | 36 ZIP members; complete named and blind 11-page builds verified from job logs |

All 472630 historical decision-policy rows: unique keys, correct fixed-delay cutoff, nonnegative counts, errors = FP+FN, exact per-origin opportunity quota (fits or updates as appropriate), matched target-block sets and class support, and aggregate counts/F1 reconstructed. When prediction bitstrings were available, their length and number of positive predictions matched the ledger. Confirmatory timing stages sum to totals and prediction/choice/work counts match across three repeats. These are historical record checks, not independent observations or a new trained-model replication. Exact historical opportunities are NOT equal resources.

## Primary result reconstructed from decisions.csv

12.5% opportunity fraction, delay one, repeat zero.

| Stream | Periodic | OnlineSGD | Adaptive | GuardedHybrid |
|---|---:|---:|---:|---:|
| Bike Sharing | 1870 | 2948 | 2669 | 2167 |
| Electricity | 6545 | 7012 | 6572 | 6763 |
| Occupancy | 613 | 67 | 2297 | 344 |
| Weather | 2364 | 2380 | 2366 | 2398 |

Old locked criterion fails, unchanged. Other streams are development only; no new locked data has been selected.

## E02 diagnostic findings

- Bike Sharing: 14 full, 3 SGD and 198 keep-choice blocks. Relative to Periodic, these categories contribute +25, +9 and +263 mistakes respectively (observed block strata, NOT action-treatment effects). On the four zero-positive blocks, Hybrid makes 128 false positives versus Periodic zero; on eight blocks with 1–8 positives, Hybrid has 130 mistakes versus Periodic 59. Thus 199 of the 297 excess mistakes occur in only 12 low-support blocks. The mean errors for age 0, 1–4, 5–16 and 17–64 since last accepted change are 11.18, 9.99, 9.60 and 10.69 for Hybrid; the two entry-censored blocks have 17 each. Age is association, not causation.
- Occupancy: 18 full, 6 SGD and 230 keep-choice blocks; relative to OnlineSGD, these strata contribute +8, 0 and +269 mistakes respectively. 199 zero-positive blocks yield 192 vs 26 mistakes; 40 all-positive blocks yield 97 vs 0. Together these strata explain 263 of 277 excess mistakes. The Hybrid ran 31 full candidate fits and 31 SGD candidates, processed 33088 training rows, and accepted only 24 changes; SGD processed 992 rows and accepted 31 updates. The comparison is not cost-matched.
- Electricity: Hybrid excess over Periodic is 218 mistakes, 204 in keep-choice blocks. It processes 73920 rows versus 71680. Frozen breach forecast has zero events in the audited test split; AUROC/AP are undefined. No claim that the forecast provides useful utility ranking is supported.
- Code review: GuardedHybrid trains both candidates at an earlier cutoff (end minus two blocks), evaluates them on two already-arrived blocks via log loss, then picks lowest loss. Periodic/SGD use the latest arrived data. This creates a candidate-age tradeoff and a different information utilization pattern; it is a plausible mechanism, not a demonstrated causal explanation. Candidate validation scores and rejected candidate future predictions are not recorded in this old ledger, so validation-to-future sign transfer and actual candidate utility cannot be reconstructed from it. Instrument development replay to log paired retain/SGD/refit losses under fixed subsequent actions, then run on known streams only. Do not infer counterfactuals by comparing different deployed trajectories.

## Reproduce

Download the five pinned ZIPs using the names in the audit script, into a folder outside the repository. Run:

```sh
python revision/nextgen/historical_audit.py ARTIFACT_DIR NEW_OUTPUT_DIR
```

The script writes primary reconstruction and age/class support/choice diagnostic CSVs across delays 1/2/4, plus audit JSON. It does not alter historical ledgers. Use a fresh output path for each replay. Local execution passed. No dependency or code changes were made to the old experiment implementation. Full end-to-end historical model reproduction and visual PDF inspection are still distinct tasks.

## Date reconciliation

Job 149999383639 reports primary verdict at 13:13:16 UTC and final artifact upload at 13:16:56 UTC on 11 December 2026 (18:43 and 18:46 IST). The earlier register heading “Deadline package: 12 December 2026” denotes a deadline, not a verified execution date; all five referenced successful runs predate that deadline. The full package is now build-verified, not yet visually/venue verified or a submission-ready new algorithm paper.

## Gate

Phase A archive/ledger verification passed. E02 observed failure diagnosis is partial: candidate sign and validation-transfer audit requires new development-only instrumentation, and plots still need to be generated. Do not advance to new confirmation or report Phase A fully closed. 
