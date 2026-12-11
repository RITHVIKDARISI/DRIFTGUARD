"""Audit the locked holdout and quantify error/resource tradeoffs without selecting a winner.
Run after confirmatory_compare.py, or from the pinned workflow artifact.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"confirmatory_revision"
KEY=["domain","delay","fraction","method"]
CPU_PRICES=(0.,.01,.1,1.,10.)
ROW_PRICES=(0.,.01,.1,1.,10.)
METHODS={"Periodic","OnlineSGD","Adaptive","GuardedHybrid"}

def frontier(q,cost):
    a=q[["errors",cost]].to_numpy(float)
    return np.array([not np.any(np.all(a<=z,axis=1)&np.any(a<z,axis=1)) for z in a])

def crossing(e,c,eb,cb):
    """Nonnegative break-even price of cost units in equally weighted errors."""
    if c==cb:return np.nan
    x=(eb-e)/(c-cb)
    return x if x>=0 else np.nan

def summarize(d,a,paired,forecast):
    assert set(d.method)==METHODS
    assert (d.latest_label_block==d.target_block-1-d.delay).all()
    assert not d.duplicated(KEY+["repeat","target_block"]).any()
    assert (d.training_rows>=32*d.sgd_steps).all()
    assert (d.accepted<=d.opportunities).all()
    assert (d.full_fits<=d.opportunities).all()
    assert (d.sgd_steps<=d.opportunities).all()
    assert (d[["monitor_cpu_ms","adapt_cpu_ms","predict_cpu_ms","total_cpu_ms","total_wall_ms"]]>=0).all().all()
    assert np.allclose(d.total_cpu_ms,d.monitor_cpu_ms+d.adapt_cpu_ms+d.predict_cpu_ms)
    assert np.allclose(d.total_wall_ms,d.monitor_wall_ms+d.adapt_wall_ms+d.predict_wall_ms)
    for _,g in d.groupby(KEY+["target_block"],sort=False):
        assert len(g)==3 and g.prediction.nunique()==1 and g.choice.nunique()==1
    assert (a.opportunities==a.budget).all()
    # Deterministic prediction/work counts must match across timing repeats.
    fixed=["blocks","budget","opportunities","accepted","full_fits","sgd_steps","training_rows","errors","tp","fp","fn"]
    assert (a.groupby(KEY)[fixed].nunique()==1).all().all()
    q=a.groupby(KEY,as_index=False).median(numeric_only=True)
    q["row_equivalent"]=q.training_rows/1024
    q["error_rate"]=q.errors/(32*q.blocks)
    # Setup/validation are per selected configuration, not per decision.
    q["pipeline_cpu_ms"]=q.total_cpu_ms+q.setup_cpu_ms+q.validation_cpu_ms
    assert not q.duplicated(KEY).any()
    q["pareto_cpu"]=False;q["pareto_rows"]=False;q["pareto_pipeline"]=False
    for _,g in q.groupby(["domain","delay"]):
        for cost,col in [("total_cpu_ms","pareto_cpu"),("row_equivalent","pareto_rows"),("pipeline_cpu_ms","pareto_pipeline")]:
            q.loc[g.index,col]=frontier(g,cost)
    q.to_csv(OUT/"cost_frontiers.csv",index=False)
    # Same opportunity count only; fixed price grid is an illustrative sensitivity.
    sens=[];cross=[]
    for key,g in q.groupby(KEY[:3]):
        assert len(g)==4 and g.budget.nunique()==1 and g.blocks.nunique()==1
        ref=g.set_index("method").loc["Periodic"]
        for r in g.itertuples():
            for cost,prices in [("total_cpu_ms",CPU_PRICES),("pipeline_cpu_ms",CPU_PRICES),("row_equivalent",ROW_PRICES)]:
                c=getattr(r,cost);b=float(ref[cost])
                cross.append(dict(zip(KEY[:3],key),method=r.method,cost_metric=cost,
                    error_delta=r.errors-ref.errors,cost_delta=c-b,
                    break_even=crossing(r.errors,c,ref.errors,b)))
                for price in prices:
                    sens.append(dict(zip(KEY[:3],key),method=r.method,cost_metric=cost,
                        price=price,objective=r.errors+price*c,
                        delta_vs_periodic=r.errors-ref.errors+price*(c-b)))
    pd.DataFrame(sens).to_csv(OUT/"cost_sensitivity.csv",index=False)
    pd.DataFrame(cross).to_csv(OUT/"break_even.csv",index=False)
    # Fixed primary endpoint. Report all streams and both prespecified comparators.
    p=q[(q.delay==1)&(q.fraction==.125)].copy()
    result=[]
    for domain,g in p.groupby("domain"):
        z=g.set_index("method")
        win=all(z.loc["GuardedHybrid","errors"]<z.loc[m,"errors"] for m in ("Periodic","OnlineSGD"))
        intervals=paired[(paired.domain==domain)&(paired.delay==1)&(paired.fraction==.125)&(paired.baseline.isin(["Periodic","OnlineSGD"]))]
        assert len(intervals)==6
        stable=bool((intervals.ci_high<0).all())
        result.append(dict(domain=domain,primary_success=bool(win),
            all_descriptive_intervals_below_zero=stable,
            hybrid_errors=int(z.loc["GuardedHybrid","errors"]),
            periodic_errors=int(z.loc["Periodic","errors"]),sgd_errors=int(z.loc["OnlineSGD","errors"])))
    verdict=pd.DataFrame(result)
    verdict.to_csv(OUT/"primary_verdict.csv",index=False)
    print("PRIMARY VERDICT (no change to locked endpoint)")
    print(verdict.to_string(index=False))
    print("PRIMARY COSTS (median of three timing repeats)")
    print(p[["domain","method","errors","budget","accepted","full_fits","sgd_steps","training_rows","total_cpu_ms","pipeline_cpu_ms","p95_wall_ms","pareto_cpu","pareto_rows"]].to_string(index=False))
    print("PRIMARY FORECASTS")
    print(forecast[forecast.delay==1].to_string(index=False))
    paper_tables(q,verdict,paired,forecast)
    return q,verdict


def paper_tables(q,verdict,paired,forecast):
    """All primary methods and domains; no selected favorable cases."""
    p=q[(q.delay==1)&(q.fraction==.125)]
    lines=[r"\begin{tabular}{llrrrr}",r"\hline",
           r"Stream & Method & Errors & F1 & Rows & CPU (ms) \\",r"\hline"]
    for r in p.itertuples():
        lines.append(f"{r.domain} & {r.method} & {int(r.errors)} & {r.pooled_f1:.3f} & {int(r.training_rows)} & {r.total_cpu_ms:.2f} "+r"\\")
    lines.extend([r"\hline",r"\end{tabular}"])
    (OUT/"primary_cost.tex").write_text("\n".join(lines)+"\n")
    b=verdict.set_index("domain").loc["BikeSharing"]
    pp=paired[(paired.domain=="BikeSharing")&(paired.delay==1)&(paired.fraction==.125)]
    lines=[r"\begin{tabular}{lrrr}",r"\hline",
           r"Baseline & $\Delta$ errors & Block length & 95\% interval \\",r"\hline"]
    for r in pp.itertuples():
        lines.append(f"{r.baseline} & {r.delta_errors} & {r.length} & [{r.ci_low:.2f}, {r.ci_high:.2f}] "+r"\\")
    lines.extend([r"\hline",r"\end{tabular}"])
    (OUT/"primary_bike_paired.tex").write_text("\n".join(lines)+"\n")
    status="met" if b.primary_success else "did not meet"
    interval="All six descriptive intervals for the two prespecified comparisons exclude zero in favor of GuardedHybrid." if b.all_descriptive_intervals_below_zero else "At least one descriptive interval does not exclude zero in favor of GuardedHybrid."
    text=(f"On the additional Bike Sharing holdout, GuardedHybrid {status} the locked primary criterion: "
          f"{int(b.hybrid_errors)} errors versus {int(b.periodic_errors)} for Periodic and {int(b.sgd_errors)} for OnlineSGD. "
          +interval+" This is one additional chronological history, not a population-level significance test. "
          "The timing medians are from three repeated local replays and are not three independent accuracy trials.")
    (OUT/"primary_verdict.tex").write_text(text+"\n")
    f=forecast[(forecast.domain=="BikeSharing")&(forecast.delay==1)].iloc[0]
    (OUT/"primary_bike_forecast.tex").write_text(
        f"The Bike Sharing risk forecast scored {int(f.n)} blocks with {int(f.events)} F1-breach events; "
        f"its Brier error was {f.brier:.3f}, compared with {f.prior_brier:.3f} for the historical prevalence forecast.\n")


def self_test():
    x=pd.DataFrame({"errors":[1,2,1,3,1],"cost":[3,2,4,4,3]})
    assert frontier(x,"cost").tolist()==[True,True,False,False,True]
    assert crossing(2,4,4,2)==1
    assert np.isnan(crossing(5,4,4,2))
    assert np.isnan(crossing(3,2,4,2))
    print("Cost analysis: Pareto dominance and break-even self-tests passed")

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args();self_test()
    if not args.self_test:
        summarize(pd.read_csv(OUT/"decisions.csv"),pd.read_csv(OUT/"aggregate.csv"),
            pd.read_csv(OUT/"paired.csv"),pd.read_csv(OUT/"forecast.csv"))
