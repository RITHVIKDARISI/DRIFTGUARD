# Phase A closure: exact historical candidate diagnostics

Original public sources transferred into the local Python execution environment and verified byte-for-byte by SHA-256. Electricity and Weather came from the existing repository's pinned revision/data files at 7a4ca77633fbcc206e7d7fe9eb6bd81d6725c137. Bike Sharing hour.csv was recovered from the public mirror https://github.com/muditp19/UCI_Bike-sharing-dataset/blob/master/hour.csv, blob 1592203bdf41d855ec8d254524df32e52cc2a11a, identical to the original UCI CSV SHA in the archived bike_provenance.json. Occupancy uses the archived raw CSV. The mirror is an exact byte source, not an additional independent history. A temporary Drive transfer was used for these public CSVs only because local direct network resolution was unavailable; no manuscript was transferred. Original source bytes remain outside new Git commits.

## Executed Python replays

Using OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and the previously committed candidate_diagnosis.py, with hash-verified archive 16523734776. Run from revision/nextgen, with a fresh output directory for each.

```sh
python candidate_diagnosis.py ARCHIVE.zip OUT_BIKE --domain BikeSharing --csv hour.csv
python candidate_diagnosis.py ARCHIVE.zip OUT_ELEC --domain Electricity --mode lag1_no_price --csv ../data/elec.csv
python candidate_diagnosis.py ARCHIVE.zip OUT_WEATHER --domain Weather --csv ../data/weather.csv
python candidate_diagnosis.py ARCHIVE.zip OUT_OCC
```

| Domain | Blocks | Opportunities across 3 delays | Candidate/horizon rows | Prediction, choice, error mismatches |
|---|---:|---:|---:|---|
| Bike Sharing | 643 | 78 | 466 | 0, 0, 0 |
| Electricity | 1687 | 210 | 1258 | 0, 0, 0 |
| Weather | 670 | 83 | 492 | 0, 0, 0 |
| Occupancy | 760 | 93 | 552 | 0, 0, 0 |
| Total | 3760 | 464 | 2768 | 0, 0, 0 |

See e02_exact_replay.json for all delay checks and SHA-256 of outputs; e02_selected_candidates.csv summarizes all fixed-horizon selected candidates. These are overlapping retrospective candidate outcomes, not independent observations or cumulative policy effects. At H=1: Bike selected 52, harm 16; Electricity selected 175, harm 41; Occupancy selected 74, harm 1; Weather selected 62, harm 14. At H=4: harm 17/52, 57/175, 2/74, 25/62, respectively. Thus positive short recent validation log-loss gain does not imply positive future mistake gain. No causal attribution to age or class support is warranted from observational strata. The old locked Bike criterion failed and remains immutable.

An earlier exploratory JavaScript Newton solver cross-check yielded mismatched Bike fingerprints and errors 1990/1898/1857 vs 2167/2098/2053; its Electricity fit did not converge. These are unsuccessful alternatives, not the historical reproduction. The exact Python replays above resolve the reproducibility issue for all four historical GuardedHybrid settings at the specified budget and delays. They do not recreate every historical model fit or constitute external reproduction. The older ledger evidence remains immutable and its 472630-row audit is unchanged. No GitHub workflows dispatched or retried.

Phase A scope closed: archived checksums, ledger reconstruction, exact historical candidate replay, age/support/delay figures, validation-to-future diagnosis. New scientific design and independent testing remain separate phases. No new holdout exposure.
