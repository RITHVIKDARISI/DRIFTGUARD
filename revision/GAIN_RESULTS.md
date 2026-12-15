# GainNewton algorithm evidence — 15 December 2026

Both author acceptances of the preceding frozen 13-page manuscript were reported by the corresponding user in chat on 15 December. The new 15-page draft is a separate revision. No signature, third-party review, external similarity report, or submission authorization has been fabricated.

## Locked experiments
- Curvature diagnostic protocol: 9b4aaa60e628694215d972736c7979627744fe18. 43 streams, 8 methods, 3 delays: 1032 configurations; 3096 sampled binary-prediction causality checks passed. 20881 gradient calls, 664328 training-row presentations, 11932 Hessians/solves. Primary criterion failed. Synthetic means: SGD .702710, Adam .701505, AdaptiveCurvature .665337, BlockNewton .657747, EWMA05 .656362. Fixed forgetting wins. On real proxies adaptive curvature no worse than both fixed forgetting rates on only 1/3 histories. The old evidence is preserved.
- Gain protocol: fe41ee8571174bcc81c3eb0794a0beb0cd7c6387, committed before executing fresh seeded streams. The preceding study informs the new gain design. No first-of-kind or external preregistration claim. 40 synthetic streams (five families, eight new seeds each) and two historical proxies. 10 methods x 42 streams x three delays = 1260 configurations. Primary criterion **PASS**. 3780 sampled unavailable-label probability perturbations passed per execution. Two complete executions gave exact equality of all non-timing result rows and summary JSON. All 126 stream/delay groups passed equal gradient-work accounting across updating methods; 27270 gradient calls, 862560 training-row presentations, 12120 Hessians/solves, 9090 monitor calls in the aggregate test ledger. Counts include competing methods and delays, not independent data points.

| Method | Delay 1 | Delay 2 | Delay 4 |
|---|---:|---:|---:|
| Frozen | .74772 | .74812 | .74939 |
| SGD | .70485 | .70949 | .71013 |
| NormalizedSGD | .70405 | .70376 | .70822 |
| Adam | .70592 | .70671 | .71427 |
| BlockNewton | .65484 | .65703 | .66445 |
| EWMA05 | .65567 | .65902 | .66861 |
| EWMA09 | .67528 | .68113 | .68712 |
| GainSGD | .67411 | .67622 | .67983 |
| GainAdam | .76570 | .76673 | .77281 |
| GainNewton | **.62241** | **.62598** | **.63158** |

Mean synthetic log loss: GainNewton is 4.95% below BlockNewton at delay one and 11.70% below SGD. Mean error counts at delay one 1153.425 vs 1299.475 (BlockNewton), 1300.950 (EWMA05), 1402.150 (SGD). Stratified seed-bootstrap (descriptive, not simultaneous) mean difference vs BlockNewton -0.03243, 95% interval [-0.04627,-0.01547]; vs EWMA05 -0.03326 [-0.04673,-0.01640]. Stationary margin 0.00000307968 vs allowable .005. Family means (GainNewton/EWMA05): abrupt .71346/.88615; gradual .66082/.65445; recurring .73079/.73079; covariate shift .41397/.41397; stationary .59301/.59301. Against EWMA05 12 wins, 7 losses, 21 ties within 1e-12. Improvement concentrated in abrupt drift, not all drift types.

## Real-data and resource limitations
Victoria2012 (statsmodels MSTL fixture, 3552 retained rows, source SHA256 e772d225333d969376ce7429e518c6a3b6b69d620c73c6c4959b806d3e947a23): GainNewton 82 errors / .1507307336 log loss versus EWMA05 92 / .1515136942. Unemployment (plotnine economics_long.csv, 560 retained rows, source SHA256 ba48779f632a63facf11e358cb53e0af2a8965f792d8010a8d275d9d5274add8): GainNewton 89 / .7031381775 versus best GainAdam 88 / .7005467980. Artificial feedback delays and short histories. No general field superiority. At primary synthetic setting each updating method processes 25 gradient evaluations and 800 training rows per stream. GainNewton additionally uses Hessians, solves, and monitoring. Median repeat-run local CPU 3.0676 ms vs EWMA05 2.62614 ms and SGD 1.65203 ms; calibration median .097145 ms. Excludes initial fitting and tuning, not production latency. Storage O(p^2), dense solve O(p^3). No equal-CPU claim. New result tests update strength under fixed schedule, not learned refit-timing superiority.

## Reproduction
Run from revision directory with Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, statsmodels 0.14.6, matplotlib 3.10.8, plotnine 0.15.3:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python curvature.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gain_gate.py
Each writes CSV aggregate rows, family comparisons, and JSON with provenance. Exact executed source Git blobs: curvature ee1795442cdc9806c8f17a287d12abbcd71b7f21, gain f4be237961893c213ca4dae7eac91663fed35f1a.
Local output SHA256: curvature_results.csv 7f09b8026d0d4d30fa54a3a95af6ad2935e378fc21fee261ca6c7b38e51d6c13; curvature_summary.json c21930dd2818da377c5070a8645b79a53d6d0f310ce8692127443be79c6b57f4; gain_results.csv ca72452a5512063a035c599ab2d8914760e8e2a03e635fd8b9b04c6c7ed91c73; gain_results_first.csv b1be0763cc4c3fa74b4d1f70bb215f471e135681ff8b69e74cb52a6a02337f55; gain_summary.json ea2a5d4551e5bab97bb412411016b730e31f19f08ebc24457f4aa623bc755407; gain_paired.csv 3811cea83468ac4dcdc73e29c235bceee3851c8ebff68bbccb34d58a602bcc85. CSV timings vary. Full local CSV and JSON outputs delivered separately to user, not committed in this update.

## Manuscript
Conditional gain extension to existing TeX, new wrappers DriftGuard_GainNewton_Blind.tex / Named.tex. Both compiled three times locally, 15 pages each, rendered and inspected, no final undefined references or overfull hbox warnings, blind author-name check passed. Named PDF SHA256 98dd3dc5e91a8bb9f3833fc096006a0e535deedef4878b0654d0f98402e7ec0a; blind PDF 747d833dbcf5b748cf6f3a8293a6931f1d3c2692cb42ffc5f3278c9077075317. Previous frozen PDFs not replaced. Author acceptance for old version reported; new draft requires authors' review. External independent replication and official similarity clearance remain outstanding. No new workflow dispatched or conference submission performed.
