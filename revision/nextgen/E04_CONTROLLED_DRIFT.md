# E04 controlled-drift development smoke (2026-12-11)

Not locked confirmation. All seeds here are exposed development seeds and must not be reused as a fresh holdout.

Full planned development run: eight mechanisms, 30 seeds each, 160 blocks; 240 histories and 78,720 training counterfactual rows generated. Local execution timed out after 200 seconds before calibration/evaluation results. Incomplete run manifest and log retained separately. No GitHub Actions run or retry.

Separate smaller run: four seeds per mechanism, one seed per training, calibration, validation, and evaluation split; 96 blocks. Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u controlled_drift_smoke.py synthetic_smoke` (output directory must not exist). Exit 0. 3,776 counterfactual rows in each training, calibration and evaluation split; 72 validation and 72 evaluation trajectories. All declared work caps respected. This is a proxy work cap, not a proof of matched actual CPU or full resource accounting.

Benefit MAE 0.0335768905 vs zero 0.0555006124 (39.50% lower); mean coverage 0.896981; 36 harmful actions among 522 positive lower bounds. Validation selected CUSUM threshold 0.3; 3% practical gate with no extra charge retained CUSUM. Equal-regime average relative mistake reduction versus selected CUSUM: point 2.141%, 4 wins and 4 losses, worst -3.623%; LCB -2.645%, 3 wins and 5 losses; fallback 0.238%, 2 wins, 4 ties, 2 losses, worst -6.769%. Bypass ties all. These are descriptive only. The seed bootstrap output is degenerate because only one evaluation seed exists per mechanism; it is not a meaningful inferential confidence interval. No superiority or safety claim. Full E04 and all remaining gates stay open.

Code: controlled_drift.py and controlled_drift_smoke.py. Outputs: results/exploratory-20261211-v1/synthetic_smoke; incomplete run: results/exploratory-20261211-v1/synthetic_incomplete. Next: optimize computational pipeline, larger disjoint-seed development study, stronger comparator audit and actual resource accounting; only freeze after meeting development gates.
