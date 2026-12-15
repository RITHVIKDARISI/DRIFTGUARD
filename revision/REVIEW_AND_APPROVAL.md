# Submission gate and independent-review checklist — 15 December 2026

**Status: both authors' acceptance of the frozen 13-page manuscript was reported by the corresponding user in chat on 15 December 2026. External reviewer and similarity clearance remain pending; no independent signatures obtained.** Frozen manuscript source commit 6c1867b3a371811a19746c60e926625f7a35f547. Named PDF SHA256 987022164b538e9a8b4c2c609c3a9b6db038de810dd32f8d9046d2874fd148e3; blind PDF SHA256 05eaf5192020bcfac29be60441d77ef86d92c34e7cdfe1abd2050aa6bc7783cb.

## Independent reviewer
Obtain the confirmatory artifact from https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48789758922/artifacts/16523909216 . Extract locally. Verify the decisions.csv SHA256 6694d7362ac18247ef8957b9a9cfb5387b82a258cac01a9e0046d9bd1efbb195. Run the supplied local archive audit and Occupancy replay scripts, plus revision/selector_audit.py on decisions.csv and revision/fresh_gradient.py in a clean environment (Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, sklearn 1.8.0, statsmodels 0.14.6). Expected 180480 archive decisions, 576 aggregates, 432 paired point estimates; 72960 Occupancy predictions; 48 selector configurations with 576 perturbations and 48 regret checks; 252 fresh gradient configurations and 756 causality checks. Reproduce original datasets independently where possible, inspect leakage, preprocessing, exact budget/resource accounting, errors and uncertainty; retain negative endpoints. Timing may differ. Report reviewer identity, independence/conflicts, environment, hashes, commands, outcomes and discrepancies, per-stream raw data status, verdict and written confirmation. Local checks are not independent third-party replication.

## Similarity screen
Local TeX audit: 24 unique bibliography keys, 25 citation mentions, zero missing, duplicate or uncited bibliography keys. Blind PDF body had 3039 of 3787 exact normalized eight-word windows matching the previous version of the same paper (80.25% self-overlap; not a similarity-service score), and 11 overlapping repeated twelve-word sequences from repeated results-template wording. Limited public phrase searches found no clear exact external match; not comprehensive. Need authorized Turnitin/iThenticate report for exact PDF and human review of each match (including earlier public repository versions). Record date, report ID, settings, exclusions, report and disposition. Similarity is not a plagiarism verdict: https://www.crossref.org/documentation/similarity-check/similarity-report-understand/ . No external database clearance obtained.

## Author approval
Each listed author must personally approve the exact version, authorship, affiliations, contributions, correspondence, experimental outcomes, citations, AI disclosure, data/code rights, ethics requirements or documented non-applicability, funding, competing interests, prior dissemination, no simultaneous submission, venue/track and final submission. Record corrections before signature. No declarations inferred.
- Rithvik Darisi: acceptance of the frozen version reported by user, 15 December 2026; separate signed declaration not obtained.
- Syed Haseena: acceptance of the frozen version reported by user, 15 December 2026; separate signed declaration not obtained.
- Independent reviewer confirmation: PENDING.
- External similarity report: PENDING.
- Venue/track and authorization: PENDING.
Do not submit a superiority claim; locked outcomes failed. A properly framed empirical evaluation submission remains conditional on real review, clearance, and author approval. No submission authorized by this checklist.

The subsequent 15-page GainNewton revision adds new evidence; the prior acceptance does not automatically approve this new version. See GAIN_RESULTS.md. Its synthetic primary criterion passed; real-data superiority is not established.
