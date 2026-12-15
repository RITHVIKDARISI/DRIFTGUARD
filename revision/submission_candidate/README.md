# DriftGuard — empirical conference draft (15 December 2026)

**Status: author-review candidate, not cleared for submission.** The algorithm superiority gate remains failed. This version takes the empirical/negative-results framing explicitly allowed by the master plan; it does not freeze the adaptation algorithm or initiate a new confirmatory evaluation. The original manuscripts and research evidence are unchanged. No venue has been selected or verified.

## Directory map
- `paper/DriftGuard_Empirical.tex`: single LaTeX source for named and anonymous drafts; four generated table inputs in the same directory.
- `scripts/`: fixed-trace state selector, HAT cloning microbenchmark, and table generation.
- `results/`: exact small source tables and newly executed diagnostic results.
- `MANIFEST.sha256`: checksums for source and small result files.
- `SUBMISSION_CHECKLIST.md`: remaining scientific and venue/author gates.
- Earlier evidence remains under `../nextgen/` and the original `../paper/`.

## Reproduction
Python 3.13.5; earlier pinned dependencies: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0; River 0.27.0 and Narwhals 2.28.0 (see actual environment versions in `results/environment.json`). Source input checksums are enforced by `state_selector_audit.py`. Use the full historical archive 16523734776 and public input CSVs listed in `../nextgen/E02_PHASE_A_COMPLETE.md`; the exact River release-build artifacts are documented in `../nextgen/ARF_RESOURCE_EVIDENCE.md`. The HAT trace archive is the previously delivered `DriftGuard_hybrid_effectiveness_evidence.zip`, containing `hat_shadow_dev_v1/ledgers.jsonl.gz`, whose SHA-256 is checked against its summary. Large historical archives and wheels are not included in Git; preserve them separately. The earlier selector diagnostic uses fixed traces; the live update below reruns measured admission and model training. Timing measurements are environment dependent.

From this directory, with actual paths substituted and fresh output directories:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/state_selector_audit.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR HAT_RUN NEW_SELECTOR_OUT
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/clone_audit.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR NEW_CLONE_OUT
python scripts/build_tables.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error -jobname=DriftGuard_Empirical_Blind DriftGuard_Empirical.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=DriftGuard_Empirical_Blind DriftGuard_Empirical.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=DriftGuard_Empirical_Named '\def\namedversion{1}\input{DriftGuard_Empirical.tex}'
pdflatex -interaction=nonstopmode -halt-on-error -jobname=DriftGuard_Empirical_Named '\def\namedversion{1}\input{DriftGuard_Empirical.tex}'
```

For the full protocol and original comparator runs see `../nextgen/MASTER_TRACKER.md`. Do not send the named file or the private repository link to a double-blind venue. Review exact venue rules and anonymize all supplementary material before sharing. Do not unpickle externally supplied model objects.

## Live selector update (15 December 2026)
The final section in the revised ten-page draft reports a new live development replay, not only a fixed-trace diagnostic. `scripts/live_selector.py` uses the same 231 prior validation blocks to fit the ridge head; `scripts/audit_live.py` independently reads ledgers, recomputes issued mistakes, confusion matrices, label visits and observed CPU accounting. The six previously exposed histories remain development-only. The new results, calibrated admission profiles, causal/equivalence check summaries and compressed individual JSONL ledgers are under `results/live/`. Run each domain once in a fresh directory; do not overwrite the measured evidence. This is an author-review empirical candidate, not an algorithm freeze or permission to submit. The revised blind/named PDFs compile to ten A4 pages; a specific venue may have a different limit.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/live_selector.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR HAT_RUN NEW_LIVE_OUT calibrate
for domain in BikeSharing Electricity Weather Occupancy SP500Direction WaterFlowDirection; do
  python scripts/live_selector.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR HAT_RUN NEW_LIVE_OUT "$domain"
done
python scripts/audit_live.py INPUTS ARCHIVE.zip RIVER_DATASETS_DIR NEW_LIVE_OUT
```

The `calibrate` part must precede all domain runs. Timing changes may alter admission decisions. The old diagnostic and prior paper version remain in Git history; the complete paper source is kept in one current candidate directory. The internal package contains author metadata and must not be shared as a double-blind supplement. Review artifact anonymization and access to original input sources independently.
