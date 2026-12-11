# Initial related-work differential matrix

Search date 11 December 2026. Targeted searches of authoritative proceedings, publisher/institutional records for cost-aware retraining, proactive drift adaptation, delayed feedback, performance estimation, contextual bandits with knapsacks, uncertainty and safe-policy selection. This is a verified starting matrix based on available abstracts/records, not an exhaustive systematic review or completed full-paper/implementation audit.

| Source | Established idea | Difference to investigate / next action |
|---|---|---|
| Piaseczny, Shisher, Wang & Brinton, RCCDA, NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d1b6d954a204267fd334cbaf9cd4af-Abstract-Conference.html | Past-loss update control under resource constraint, Lyapunov drift-plus-penalty | Compare multi-action paired horizon gain with delayed rewards; audit original code and reproduce original setting before adapting |
| Žliobaitė, Budka & Stahl, Neurocomputing 150:240–249, 2015, https://doi.org/10.1016/j.neucom.2014.05.084 | Updates as investment, cost/benefit framework | Not first cost-aware adaptation; differentiate reachable-state target and prequential ledger |
| Guerrero Cano, Aguiar & Cano, Anticipating to Change, https://doi.org/10.1007/s10994-025-06945-4 | Proactive adaptation definition and VFDT comparison | Explicit delayed action utility under hard charges; verify issue year/full method and comparator |
| Garg et al., ICLR 2022, https://research.google/pubs/leveraging-unlabeled-data-to-predict-out-of-distribution-performance/ | Unlabeled target performance prediction, ATC | Frozen performance is not candidate gain; compare risk forecasting, avoid label-free novelty |
| Joulani, György & Szepesvári, ICML 2013, https://proceedings.mlr.press/v28/joulani13.html | Delayed feedback online-learning analysis | Explicit reward release for stateful classifier maintenance; no inherited regret bounds without assumptions |
| Gama, Sebastião & Rodrigues, Machine Learning 2013, https://doi.org/10.1007/s10994-012-5320-9 | Prequential stream evaluation | Common prediction IDs, causal delay, resource ledger |
| Gomes et al., Machine Learning 106:1469–1495, 2017, https://doi.org/10.1007/s10994-017-5642-8 | Adaptive Random Forests | Strong nonlinear comparator; pin implementation and verify timing/charges |
| Gama et al., ACM CSUR 2014, https://doi.org/10.1145/2523813 | Drift taxonomy | Ground synthetic mechanism distinctions |
| Kolter & Maloof, JMLR 8:2755–2790, 2007, https://jmlr.org/papers/v8/kolter07a.html | Dynamic Weighted Majority ensemble | Different action space; evaluate ensemble under parity |
| Zhao & Shen, KDD 2025, https://arxiv.org/abs/2412.08435 ; https://lifan-zhao.github.io/publication/proceed/ | Proactive parameter adaptation for forecasting | Binary classification and paired delay/resource target; audit final metadata/method |
| Mougan et al., AAAI 2023, https://doi.org/10.1609/AAAI.V37I12.26755 | Explainable uncertainty, deterioration monitoring | Paired intervention utility, not only risk explanation; verify authors and full method |
| Agrawal, Devanur & Li, COLT 2016, https://proceedings.mlr.press/v49/agrawal16.html | Contextual bandits with global knapsack constraints | Stateful maintenance and counterfactual offline labels differ; no transferable guarantee assumed |
| Gibbs & Candès, NeurIPS 2021, https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html | Adaptive conformal coverage frequency | Delayed overlapping rewards and selective action uncertainty; not unconditional conditional coverage |
| Laroche, Trichelair & Tachet des Combes, ICML 2019, https://proceedings.mlr.press/v97/laroche19a.html | Safe policy improvement with baseline bootstrapping | Stream-maintenance fallback under costs; do not transfer MDP safety guarantees |
| Delayed labelling evaluation for data streams, https://doi.org/10.1007/s10618-019-00654-y | Verification-latency stream evaluation | Per-record releases and action utility; audit full protocol |

Closest overlap: RCCDA, earlier cost-sensitive/proactive adaptation, constrained contextual bandits and safe policy improvement. Combination alone does not establish novelty. Full-text method audits, broader search, code/license checks and faithful comparators remain mandatory. Gate G2 open.
