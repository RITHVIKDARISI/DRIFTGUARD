"""Create the incremental table from archived CSV, with provenance and checks."""
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parent/"results"
p=root/"incremental_revision"
b=root/"budget_revision"
s=pd.read_csv(p/"aggregate.csv")
audit=pd.read_csv(p/"budget_audit.csv")
assert (audit.updates==audit.cap).all()
d=pd.read_csv(p/"decisions.csv")
assert len(d)==s.blocks.sum()
assert (d.latest_label_block==d.target_block-1-d.delay).all()
q=s[(s.delay==1)&(s.fraction==.125)&~((s.domain=="Electricity")&(s["mode"]=="lag1_all"))]
assert len(q)==6
old=pd.read_csv(b/"aggregate.csv")
old=old[(old.delay==1)&(old.budget_fraction==.125)&(old.policy=="Periodic")]
m=q[q.method=="Periodic"].merge(old,on=["domain","mode","delay"],suffixes=("_inc","_budget"))
assert len(m)==3 and (m.errors_inc==m.errors_budget).all() and (m.updates==m.fits).all()
lines=[r"\begin{tabular}{llrrrr}",r"\hline",r"Stream & Policy & Errors & F1 & Rows & CPU \\",r"\hline"]
for r in q.itertuples():
    lines.append(f"{r.domain} & {r.method} & {r.errors} & {r.pooled_f1:.3f} & {r.training_rows} & {r.update_cpu_ms:.2f} "+r"\\")
lines += [r"\hline",r"\end{tabular}"]
(p/"primary_incremental.tex").write_text("\n".join(lines)+"\n")
print("Verified incremental ledger and matching periodic control across both archives.")
