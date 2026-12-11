# Next-generation method specification: development v1

Status: Phase B working specification, not a locked protocol or novelty proof. All four existing streams have already been inspected. Phase A resolved the source blocker. The old failed locked Bike Sharing criterion is immutable.

## Estimand and causal timing

At end of block t, I_t contains features through t, deployed model m_t, past predictions and decisions, and only labels with release <=t. For action a in {retain, SGD, full recent-window fit}, construct m_t^a from I_t. Define
`G_H(t,a)=(1/(HW)) sum_{k=1..H} sum_{i in B_(t+k)} [1(m_t(x_i)!=y_i)-1(m_t^a(x_i)!=y_i)]`,
with no further adaptation in either branch. Retain has zero benefit. Gamma=1 in this pilot. Constant-delay d rewards release at t+H+d; general per-record rewards release at the latest required label arrival, or are censored if missing. This is predictive utility on exogenous fixed replay, not downstream economic or causal behavior effects. Realized policy utility differs because later actions change the incumbent.

### Scoped propositions (elementary, not claimed novel)

1. Risk-benefit separation: frozen predictions (0,0,0,0), candidate (1,0,0,0), possible truth (1,1,0,0) or (0,1,1,0). Frozen model makes two errors in both worlds and has the same error breach. Candidate makes one or three errors; utility +1 or -1. Even perfectly known frozen error count cannot identify action utility generally.
2. Feasibility: from budget B>=0, reserve nonnegative verified upper bound u<=remaining before an operation, including unavoidable serving. Settle charge c<=u, release u-c. Induction gives nonnegative balance. Failed work is charged conservatively, actual overruns must be logged and stop the run. Guarantee applies to correctly bounded declared charges, not CPU/latency.
3. Conditional benefit: on event E that all feasible action LCBs are valid, HW*LCB(a)-lambda*c(a)>0 implies positive fixed-horizon net utility on E. Empirical residual quantiles do not establish E under arbitrary shift. Positive local net benefit does not prove full trajectory improvement. No dynamic-regret theorem is asserted.

## Candidate design and falsifiable hypotheses

State includes live age, arrived prevalence and change, served error and log-loss trend, current unlabeled prediction probabilities/margins, covariate shifts, recent gradient magnitude/alignment/stability, model norm, current model loss on arrived rows and class centroid separation. Cheap state predictions before candidate training; no future truth, target prevalence, true regime or eventual cost as feature. H=1/4/8, d=1/2/4, four development exploration policies. Use reward-embargoed chronological splits. Overlapping rows and rollouts are dependent.

E03: compare zero, unconditional mean, ridge, compact histogram gradient boosting, two-stage sign/magnitude (P(positive)*mean positive magnitude minus P(negative)*mean negative magnitude). Equal-domain validation MAE; zero included and preferred on ties. Record MAE, sign, bias, empirical coverage, width, positive lower-bound harm. MAE does not equal policy efficacy.

Initial E05 pilot: H=4, d=1, two discretionary budget fractions .025/.125 of full gradient fit per block. Fit HGB heads on first 40% of each historical 60% prefix, calibrate residuals 40–50%, tune 50–65%, evaluate 80–100%, reward embargo enforced. Score = HW*predicted benefit - lambda*action charge / incremental charge. Point, residual-LCB, baseline fallback variants; six baseline families frozen/periodic/SGD/random/delayed loss/CUSUM-like. Tune reference and controller before exploratory evaluation. Fallback when support poor or no positive score. Full prior-art and comparator matrix still pending.

H1: benefit estimates improve on zero. H2: lower bounds reduce harmful selection without excessive missed benefits. H3: positive practically meaningful trajectory effect vs validation-selected feasible baseline under same cap, without unacceptable worst-stream deterioration. H4: fallback lowers downside. All may fail. Do not confirm an algorithm when development evidence does not support it.

## Resource accounting pilot

Fixed-gradient row-feature visit proxy: SGD=2WD; full=2*20*min(32W,arrived_rows)*D; mandatory common=4WD per block reserved before optional work; learned monitor=64WD+2*60*7 per decision; loss/CUSUM=8WD. These are declared deterministic accounting charges, not independently validated operation or full compute bounds. WorkBudget enforces charges, candidate fits after admission; common initialization separately recorded. Fixed known-horizon pacing allows one full-fit burst inside total cap. Stage CPU timings are descriptive, not full-pipeline latency; preprocessing is precomputed. Full resource measurement, rejected and failed work auditing, anytime token bucket and per-record variable/missing feedback integration remain open. No production savings claim.

E03 and E05 negative pilots falsify naive effectiveness assumptions; maintain empirical framing until new evidence earns a better claim. The algorithm is not ready to lock.
