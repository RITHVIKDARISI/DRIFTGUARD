# Four-stream E03/E05 development pilot v1

Executed locally with Python 3.13.5, numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0, scipy 1.17.0, Linux x86_64. Hash-gated original CSVs, Occupancy inside archive 16523734776. All four streams already inspected; first 60% of complete lagged blocks, no new holdout. Use fresh output dirs from revision/nextgen:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development_benefit.py INPUTS ARCHIVE.zip NEW_BENEFIT_OUT
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python resource_replay.py INPUTS ARCHIVE.zip NEW_BENEFIT_OUT/counterfactuals.csv NEW_RESOURCE_OUT
```
Exact tested source blobs and all small result/validation tables under results/exploratory-20261211-v1, no huge ledger committed. Full offline ledger 45,965,472 bytes; reproducible SHA-256 fdc4fa5ae19b4ab9a0ff918f2517544b893475709a92e9356d31fa1ee636c19b.

## E03 results
125,592 overlapping offline rows: Bike 20,616, Electricity 58,344, Weather 21,696, Occupancy 24,936. 48 perturbation checks pass. Equal-domain validation selected zero in 36 cells, HGB in 16, hurdle in 20. Compared to zero: 10 wins/36 ties/26 losses out of 72 overlapping cells. Mean normalized MAE 0.067837 vs zero 0.067418. Nominal empirical 90% residual coverage 0.6667–1.0000; harmful positive lower bound 21/515. No reliable shift-robust calibration or efficacy established.

## E05 results
184 validation and 72 exploratory evaluation trajectories, 72 prefix causal policy checks pass. Zero declared deterministic charge-cap violations across 256 trajectories. Six baseline families, three learned variants, two common caps, d=1/H=4. All 24 learned-vs-validation-selected-base comparisons preserved.

| Method | Wins/ties/losses | Mean relative error reduction (positive better) |
|---|---:|---:|
| Point | 3/0/5 | -9.51% |
| LCB | 5/0/3 | -7.56% |
| Fallback | 3/3/2 | -1.81% |

Worst downside: low-budget Occupancy, point 582 vs SGD 311 errors (+87.14%), LCB 438 vs 311 (+40.84%), fallback 404 vs 311 (+29.90%). At high cap LCB 270 vs 311; fallback ties SGD. Bike improvements exploratory only; old locked failure unchanged. Learned monitor can consume resource needed for cheap baseline; fallback still pays monitoring. Next design should test validation-selected baseline-only bypass and reserve baseline work before optional monitoring. Do not treat zero violations or win count as evidence of full compute parity or average superiority.

Exact result SHA-256: E03 metrics 4eead5a3991fa23b72959f6dacad444e3613a2fe4d4a0a43e0d8b8d83dab1367; E03 validation 1a07ed152dba152b8132f49964e821f3ec6b543f4669984ec77afe4f2af35275; E05 paired aa7d3418f7548896d0d8c3d051287388cdc332a1167a169fd6a9b4081079db76; E05 validation b3e61b7e452edd756520855492f6a19e5364ab12c76c0cf21474c2ffe99aab3d; E05 metrics 8d2ab541ced34282eebafa6e76fae6c02be0182278b42d68d3110723e01288c2.

Limitations: proxy work charges, precomputed features, timing not isolated/full-pipeline, no complete published comparator matrix, fixed-delay pilot only, dependent rows/single histories, no independent confirmation. Full resource accounting, synthetic regimes, nonlinear and ARF comparison, missing/variable delays, robustness/ablation, uncertainty and independent confirmation still required. No GitHub workflows launched or retried. Do not freeze/submit a superior-algorithm paper.
