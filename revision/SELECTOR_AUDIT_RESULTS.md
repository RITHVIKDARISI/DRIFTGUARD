# Delayed policy-selection audit — 15 December 2026

Protocol 598cb8728764603b02bc0fbd37f5057b6fc74d32. Run `python revision/selector_audit.py ARCHIVE_DIR/decisions.csv --out OUTPUT_DIR`. Input hash verified. All 48 combinations executed; all 576 sampled causality checks and 48 theoretical regret inequalities passed. Interleaved Hedge beat uniform selection in 42/48, but the hindsight-best fixed policy in 0/48. Expected mistakes, not observed deterministic classifier mistakes.

| Stream | Best fixed | Oracle per block | Uniform | Delayed FTL | Rolling16 | Interleaved Hedge | All-policy training rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| BikeSharing |1870|1703|2413.50|1880.00|1888.50|2114.28|81536|
| Electricity |6545|5480|6723.00|6579.75|6659.58|6684.47|219520|
| Occupancy |67|57|830.25|134.50|168.67|323.02|97888|
| Weather |2364|2133|2377.00|2391.75|2387.75|2376.52|87808|

Primary descriptive settings delay 1 and fraction .125. The best fixed and block-wise oracle are hindsight diagnostics only. The full-information selector requires maintaining all four policies; these costs are not matched against a single policy and the selector is not a deployable cost-saving claim. For r=delay+1, separate Hedge copies receive previous same-residue losses before predicting again. On [0,1] loss, the standard exponential-weights potential bound summed across residues is r log(M)/eta + N eta/8; optimizing eta gives sqrt(N r log(M)/2), in block loss units. Multiply by 32 for mistakes. This is an application of known delayed-learning theory, not a novel bound. See Joulani et al. (2013), https://proceedings.mlr.press/v28/joulani13.html. The prior locked results are unchanged and this exploratory addendum is not part of the frozen 13-page manuscript. No further superiority claim is justified.

Local result SHA256: selector_results.csv 9cb1ee9c01f55d77586d0cd65232c13be3457c9662629d36e2c9dd341526def7; selector_summary.json ef23b91a0afbc885230cae8331e1e44db4b0e7de2e97811cd733a157b586aae3. Timings are sums of archived replay timings, not new deployment measurements.
