# Implementation continuation: full development E04, E06–E08 and timing pilot
Scope: development only. No manuscript changes, submission, fresh holdout exposure or workflow dispatch. Preserve all earlier negative results.

## E04 full controlled synthetic study
Parallel driver completed the original 240-history development configuration: 80 train, 40 calibration, 40 validation and 80 evaluation histories, 8 mechanisms. Training/evaluation counterfactual rows 78,720 each; calibration 39,360. Benefit MAE 0.026857828 vs zero 0.051592571, 90% empirical marginal coverage, 442 harmful cases among 10,326 positive lower-bound candidates. Point policy +3.918% average relative error reduction vs validation-selected CUSUM (63 wins, 2 ties, 15 losses; descriptive seed bootstrap 95% 3.384–4.468%; worst seed −2.863%). LCB −2.144%, fallback −0.107%; validation bypass ties all. Point policy uses more charged work than CUSUM even under same declared cap. No new independent confirmation; this does not close scientific effectiveness.

## E01/C and E06–E08
replay_v2.py adds per-record arrivals, missing labels, chronological feature preparation, delayed scoring, model version trace, explicit budget charges, token bucket, DDM-style reactive baseline, fixed-horizon offline reward generation and quadratic nonlinear feature learner. 17 local unit tests pass, including prefix perturbation across 17 policy modes. Stress study uses exposed development seeds only, separate train/calibration/validation/evaluation seed subsets; 18 conditions, 224 validation and 1,088 evaluation trajectories, zero declared work-cap violations. Nominal reference SGD wins over learned point (−3.584% mean reduction); fallback ties SGD, but pays extra monitoring. Point worst mean on tight budget −23.65%; variable feedback −6.35%; quadratic learner comparison +0.53% mean, not a tree comparison. Stress heads transferred from nominal config except quadratic separately fitted; these are transfer tests, not tuned stress-optimal methods. No safety or superiority claim. Remaining engineering gaps: actual full-pipeline costs, failure/deadline logging, richer learner/comparator audit, complete causal/resource ledger and broader robustness/inference. Deterministic proxy is not a hardware resource guarantee.

## RCCDA-cap comparison
Official source audited at https://github.com/Adampi210/RCCDA_resource_constrained_concept_drift_adaptation_code/tree/91d0558f0b77d476b69d4e21aaa16c9e69881831, PACS policy decision 5. Independently implemented delayed loss PD queue rule, actual admitted full update adjusts queue, subject to cap; no upstream code copied (no license was identified). This is an adaptation, not reproduction of original setting. 128 validation + 160 evaluation trajectories, 32 causal checks; zero declared cap violations. V selected 0.25 at both fractions; RCCDA-cap mean mistakes 1934.1875 vs SGD 1313.9375 in this tested setting. No general comparison claim. Original reproduction and ARF/HAT/proactive published comparator remain open.

## E10 timing pilot
80 fresh forked child runs, 4 known domains, four modes, 5 repeats, randomized order, one CPU affinity and one BLAS thread; fixed accuracy/work within repeat groups. Median replay wall times for SGD vs point (ms): Bike 36.1 vs 69.7; Electricity 91.7 vs 184.1; Occupancy 40.9 vs 81.5; Weather 36.7 vs 70.6. Fallback ties SGD mistakes on all four but consumes extra work. Shared data loading/initial scaling and offline training recorded separately, peak RSS includes inherited pages, stage times aggregated, no cold-import, per-example tail/deadline or actual CPU cap claim. Full E10 remains open.

## Reproduction commands
From revision/nextgen, use fresh output directories. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
- python -m unittest -v test_replay_v2 test_primitives
- python controlled_drift_parallel.py synthetic_full_parallel --workers 3
- python stress_v2.py stress_v2_results
- python rccda_cap_study.py rccda_cap_results
- python timing_v2.py INPUTS ARCHIVE.zip timing_v2_results --reps 5
Exact tested source and all small CSV outputs/logs are committed with SHA-256 manifest. Paths in manifest are relative to local run root; committed outputs are under results/implementation-20261211/, Python files at revision/nextgen/. Older incomplete run retained. No new external holdout or new manuscript. Decision: do not freeze algorithm yet. Scientific effectiveness and strong comparisons still open; negative empirical framing remains viable.
