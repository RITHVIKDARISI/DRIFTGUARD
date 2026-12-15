# Submission decision checklist

Candidate compiled 15 December 2026. The desired submission date is 16 December 2026; no official conference deadline was supplied or verified.

| Gate | Evidence / decision |
|---|---|
| Historical locked endpoint | Failed; preserved (2,167 vs 1,870 periodic mistakes). |
| Current algorithm superiority | Failed/open. HAT fixed-trace ridge trails ARF at both caps; no lock or fresh confirmation. |
| State-conditioned selector | 231 validation and 952 evaluation blocks, 12 prefix tests on fixed issued traces; live cost now measured in the update below; independent validation remains absent. |
| Clone optimization | 120 paired microbenchmark trials, 360 probability equivalence checks, median ratio 0.4313; integrated in the update below; no all-state equivalence proof. |
| Resource audit | Partial; retained observed cap/deadline violations and stage costs; no hard resource guarantee. |
| Comparator fidelity | Official River ARF/HAT executed; original published-protocol replications not all done. |
| External reproduction | Not complete. Same-machine ledger audits are not independent reproduction. |
| Final paper | Named and anonymous LNCS drafts built twice each; prior nine-page version, page contact sheets visually inspected, no overfull boxes or unresolved references detected. Existing author metadata carried forward; verify it with both authors. |
| Target conference | Unknown. Verify official CFP, exact deadline/time zone, page limit, review track, policies on negative empirical studies, formatting, artifact and anonymity requirements. |
| Final approval | Both authors must approve manuscript, author order, affiliations, declarations and submission. No funding/conflict declarations added without confirmation. |
| Reviewer artifact | Full compressed historical evidence available separately; anonymous durable artifact and independent clean-machine reproduction remain open. |

**Decision:** No-go for a superior-algorithm track. Empirical/negative-results manuscript is an author-review draft only; suitable track, resource/comparator limitations, bibliography/metadata and external reproducibility still require review. Do not submit automatically or represent this as acceptance-ready.

## 15 December live implementation update
- [x] Integrated the fixed ridge head and serialization-based HAT updates into measured replay; 12 calibration and 60 evaluation trajectories across six previously exposed histories.
- [x] Local independent ledger reader reconciled 174,496 predictions, 5,453 blocks, and 20,124 events. Sixty causal and twelve deterministic-clock clone trace checks passed.
- [x] Revised named and anonymous draft compiled twice each: ten pages, no final-pass unresolved references or overfull boxes, contact sheets inspected, anonymous PDF text and metadata checked.
- [ ] Efficacy gate still fails: optimized live selector +6.66% mean reduction versus SGD at 500 microseconds/record, -3.98% versus ARF, -4.19% versus best observed feasible reference, worst -12.37%. At 100 microseconds/record, -5.01% versus best feasible reference. Three ARF tight-cap overruns and two tight-cap selector deadlines retained. No hard-cap or population-level claim.
- [ ] Measured timing: one trajectory per condition, separate calibrated profiles, no randomized repeated end-to-end timing or complete system-cost parity. External clean-machine reproduction and original comparator protocols remain open.
- [ ] Target conference/track, deadline, required format/page limit, anonymous supplement policies, both authors' approval and declarations remain unverified. Do not submit as a validated superior algorithm.

## Stronger comparator and repeated measurement continuation (15 December)
- [x] 24 validation + 30 evaluation mixture trajectories; 72 corrected causal checks; 120,512 audited predictions and 11,460 events; exact match of 24 previous reference traces. Initial clock-test mismatch documented and corrected; all measured trajectories retained.
- [x] 198 isolated timing repeats and 126 exact reference prediction digests; preserve 9 cap violations and 9 deadline misses. Serialization high-cap median ratio 0.7223, low-cap 1.0733; mixture/ARF 1.1578.
- [ ] Scientific efficacy: selected simple mixture +1.73% vs ARF, +1.52% vs best observed feasible reference, worst -0.61%, does not satisfy 3% practical criterion; validation ARF slightly better and no mixture qualifies at low cap. The learned selector remains worse than ARF. Do not freeze or expose new confirmation histories.
- [ ] Full actual resource parity, faithful original-protocol reproduction, external independent execution, venue-specific page/format/anonymity requirements and author approvals remain open. This is an empirical author-review draft, not a submission-cleared algorithm.
