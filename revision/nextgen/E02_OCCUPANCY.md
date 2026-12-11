# Development E02: Occupancy candidate transfer

Executed locally on the historical artifact 16523734776 (hash checked; archived occupancy.csv contains 20,560 records). No new holdout used, no workflow triggered. The script reconstructs the selected GuardedHybrid path using saved opportunity and hyperparameter choices, then evaluates both candidates and retain from each reachable state with no subsequent adaptation for H=1,4,8. This is not independent model selection or a rerun of the full legacy benchmark.

All 760 historical blocks (254, 254, 252 at delays 1/2/4) match the original prediction bitstrings, chosen action and mistake counts exactly. 93 historical opportunities and 552 candidate-horizon rows were reconstructed. Repeats and overlapping horizons are not independent units.

| Horizon | Selected candidate rows | Strictly fewer future mistakes | Same mistakes | More mistakes |
|---:|---:|---:|---:|---:|
| 1 | 74 | 9 | 64 | 1 |
| 4 | 74 | 11 | 61 | 2 |
| 8 | 71 | 18 | 51 | 2 |

All accepted candidates have positive validation log-loss gain by construction, but many do not change classification decisions. A few cause future harm. This supports distinguishing validation loss improvement from multi-horizon action benefit, not an assertion that existing adaptation is generally harmful. Fixed-action effects must not be summed to estimate trajectory savings (overlapping future windows and counterfactual states). At delay 1 the 18 selected full candidates produce a positive one-block mistake gain in 2 cases; none of the 6 selected SGD candidates changes the next block's mistakes. The selection loss and outcome metric differ.

Local command:
```
python revision/nextgen/candidate_diagnosis.py driftguard-confirmatory-evidence.zip NEW_OUTPUT_DIR
python revision/nextgen/historical_plots.py HISTORICAL_AUDIT_OUTPUT NEW_PLOT_DIR
```
The second command produced 3 plots locally: age_bin.png, support_bin.png, delay.png. Scripts are committed; binary plots/large ledgers are regenerated from pinned artifacts, not added to Git. Keep output directories new to avoid overwrites.

Environment used: numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0. Exact file hash gates for other domains are in candidate_diagnosis.py. The local environment could not download original UCI Bike Sharing ZIP or access raw GitHub data via direct network; no unverified substitutes used. Next run from a connected checkout with revision/data/elec.csv and weather.csv and verified hour.csv from the pinned UCI ZIP. Use --domain Electricity --mode lag1_no_price --csv revision/data/elec.csv, --domain Weather --csv revision/data/weather.csv, and --domain BikeSharing --csv hour.csv, each with its own output folder. Only Occupancy execution is verified here.

Phase A remains open pending Bike Sharing/Electricity candidate-level transfer and any historical discrepancies. Preserve all mismatch logs; do not rerun failed GitHub workflows or touch fresh holdouts.
