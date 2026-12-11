# Hybrid effectiveness development experiments

2026-12-11. All six histories were previously exposed and are development-only. No protocol freeze, confirmation exposure, manuscript edit, main merge or workflow dispatch. The authoritative master plan is unchanged.

## Scope and methods

Two separate exploratory experiments retain the common raw-input loader, chronological warmup (12 blocks), block size 32, one-block label delay, identical target IDs per history, and fixed observed total CPU caps 100,000/500,000 ns per prediction. Four historical histories: old validation at 60–75% and evaluation at 75–100% of already exposed prefix; SP500Direction and WaterFlowDirection: full available short development episodes, with the same block size and warmup. No new independent units. First experiment tunes SGD eta using five values on old validation (selected .05), then uses the same base eta for residual alternatives. Second experiment pins this SGD and the prior selected official River 0.27.0 ARF (10 trees, max depth 8, seed 11). All candidate settings selected on old validation only; two empirical reserve profiles per study derived from validation stage maxima times 1.5, persisted before evaluation. A direct official HoeffdingAdaptiveTreeClassifier (HAT, grace period 32/128, max depth 8, seed 11) is included in the second study. Selected HAT grace period 128; gated HAT grace 32, margin .02. Gate uses last 256 arrived paired issued-prediction differences and requires at least 32 paired observations; never uses the target truth in selection. Residual alternative uses bounded quadratic interactions and optional gradient updates; gated residual selected rate .8, interval 4, margin 0. Always-shadow ablations included. Shadow prediction and maintenance costs charged even on bypass. Optional update clone, failure, late result and measured overrun accounted through MeasuredBudget. SGD and direct tree/ARF mandatory training are observed-cap comparators, not hardware-enforced hard caps. Single measured run per condition; time-dependent admissions, no exact CPU parity, full external loading/serialization/offline tuning not inside primary cap. These are expert-selection experiments rather than the master plan's fixed-horizon refit benefit estimator; do not claim novelty or that G5 is closed.

## Results

Residual study: 56 validation + 48 evaluation = 104 trajectories, 48 deterministic-clock causal checks. 0 observed total CPU violations across all runs. Equal-history mean relative mistake reduction, positive better:

| Cap ns/record | Gate vs SGD | Gate vs ARF | Gate vs best observed feasible comparator | Mean measured gate CPU ns/record |
|---:|---:|---:|---:|---:|
| 100000 | 0.9919% | -12.8273% | -13.0361% | 6341.32 |
| 500000 | -0.1501% | -14.0678% | -14.2777% | 6560.04 |

Always residual +0.7200% vs SGD and -13.5558% vs ARF at both caps. The low-cap gate denies 54 optional updates and commits 67; high cap commits 121. SGD mean CPU 3663.78/3668.82 ns; ARF 80352.05/81780.27 ns. Gate worst relative error reduction against best observed feasible reference -50% both caps. Practical >=3% and no >5% history downside gate fails. The stronger comparator reference is a retrospective per-history minimum among actually observed feasible baseline runs, not a deployable baseline choice.

HAT shadow study: 40 validation + 60 evaluation = 100 trajectories; 60 deterministic-clock causal checks. 1 total CPU violation in unselected Electricity validation gate (grace 128, margin 0), 540705 ns over 100000 ns/record aggregate cap. All 60 selected evaluation trajectories obey observed total cap. Six observed block deadline misses in high-cap always HAT (retained); no deadline misses in selected gated HAT. Validation optional estimate overruns preserved (79 always, 158 gate across search). Gate at low cap commits 253 updates and denies 223; high cap commits 476. Copying the adaptive tree substantially increases cost.

| Cap ns/record | Gate vs SGD | Gate vs ARF | Gate vs best observed feasible comparator | Mean measured gate CPU ns/record |
|---:|---:|---:|---:|---:|
| 100000 | 0.5308% | -12.8246% | -13.3440% | 86825.80 |
| 500000 | 1.1253% | -11.7959% | -12.3153% | 166043.20 |

Standalone HAT -10.9452% vs SGD, -29.4925% vs ARF at both caps. High-cap gate improves Occupancy 216 to 190 errors, still worse than ARF's 144. Worst relative gate reduction vs best observed feasible comparator -40.2778%/-31.9444%. Practical and downside gates fail. ARF mean CPU 85828.92/86832.03 ns/record; SGD 3515.22/3684.40. No overall accuracy or resource advantage claimed.

## Independent ledger arithmetic and oracle diagnosis

verify_hybrid_benefit.py does not import either new replay or fit models; reconstructs original target truth, delayed-arrival training visits, gate selection and paired evidence, error/confusion/F1, resource event arithmetic and total cap membership. Residual: 104 trajectories, 225344 predictions, 7042 blocks, 24136 measured events. HAT: 100 trajectories, 226240 predictions, 7070 blocks, 24848 measured events, one validation cap violation. Total: 204 trajectories, 451584 predictions and training visits, 14112 blocks, 48984 events, 108 deterministic-clock causal perturbation checks, 43 existing regression tests passed. These are arithmetic/causal checks on one machine, not an independent clean-machine reproduction. The number of predictions is not an independent sample size for inference.

Hindsight oracle chooses the better expert *after* observing each block's truth on the fixed issued expert prediction traces (not a deployable policy or a bound on different future expert training). Residual gate oracle vs ARF -9.53296% low cap and -2.39143% high cap: selecting more cleverly between those exact residual traces cannot establish superiority. HAT gated oracle +2.89240% low cap and +7.65403% high cap; suggests state-dependent benefit forecasting might be worth investigating, not achieved performance. At high cap the existing HAT gate itself is worse than ARF and costs more, so even matching an oracle accuracy would not establish resource superiority. Do not select or report the oracle as an algorithm.

## Reproduction and evidence

From revision/nextgen, with pinned official River/Narwhals, original checksum-verified INPUTS and ARCHIVE.zip, RIVER_DATASETS_DIR, and OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1, use fresh output dirs:
- python hybrid_benefit.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR hybrid_dev_v1
- python hat_shadow_benefit.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR hat_shadow_dev_v1
- python verify_hybrid_benefit.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR hybrid_dev_v1 hybrid_dev_verified (repeat for hat_shadow_dev_v1 hat_shadow_verified)
- python -m unittest -v test_transactional_replay test_measured_transaction test_adaptive_step test_dwm_cap test_sparse_override test_replay_v2 test_primitives

Actual timed admission decisions may vary between runs. Exact original runs, full compressed ledgers and logs in local evidence archive; small CSVs, code, manifest committed. Ledger hashes recorded in each summary and manifest. Large ledger gzip files not committed due to transfer limitations. External durable raw artifact packaging remains open. No independent confirmation, no primary lock, G5 not passed. Next scientific priority: predeclare an action-specific forecast using reachable expert states, test the value and cost of shadow maintenance vs simpler observed feasible references, reduce cloning overhead; develop on broader histories without claiming novelty. No repeated testing of an exposed tail as confirmation. If robust efficacy cannot be established, the negative empirical-study route must be chosen explicitly rather than forcing a superiority claim.
