# DriftGuard submission evidence register

## 11 December 2026

- Existing revision: `9b8d68e`; original PDF is historical.
- First three-stream hard-budget run: [48741386120](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48741386120), success; negative results retained. At 12.5% allowance, Electricity without prices: Periodic 7899 errors, Adaptive 8167, both 85 fits. Weather: 2768 versus 2759, both 30 fits. Occupancy: 902 versus 2301, 29 versus 28 fits (not exactly matched).
- Benefit-aware revision: run [48741996437](https://github.com/RITHVIKDARISI/DRIFTGUARD/actions/runs/48741996437); causal smoke tests passed, complete numerical results and PDF not yet verified.
- RCCDA-cap follow-up: original peer-reviewed [NeurIPS 2025 publication](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d1b6d954a204267fd334cbaf9cd4af-Abstract-Conference.html); official [PACS implementation pinned to 91d0558](https://github.com/Adampi210/RCCDA_resource_constrained_concept_drift_adaptation_code/blob/91d0558f0b77d476b69d4e21aaa16c9e69881831/src/execute_PACS/evaluate_policy.py). Independently implemented the PD/virtual-queue rule using delayed served log loss and shared exact-budget pacing. Original code sets previous loss after appending current loss; our adaptation intentionally uses the actual preceding available loss. Not a reproduction of original training or theoretical guarantees. New results pending.
- Remaining: verify the benefit and RCCDA-cap runs; independent confirmatory stream and seeds; continuous incremental comparator; full monitoring cost; complete statistical and citation audit; PDF build, visual inspection and author confirmation; venue-specific submission checklist. No submission made.
