"""Regenerate paper tables from pinned development evidence; no model fitting."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1];r=root/'results';p=root/'paper'
name={'BikeSharing':'Bike Sharing','Electricity':'Electricity','Occupancy':'Occupancy','Weather':'Weather','SP500Direction':'S\\&P 500','WaterFlowDirection':'Water flow'}
def table(file,header,rows,fmt):
    (p/file).write_text('\\begin{tabular}{'+fmt+'}\n\\hline\n'+' & '.join(header)+r' \\'+'\n\\hline\n'+'\n'.join(' & '.join(map(str,a))+r' \\' for a in rows)+'\n\\hline\n\\end{tabular}\n')
a=pd.read_csv(r/'historical_primary.csv').pivot(index='domain',columns='method',values='errors');table('historical.tex',['History','Periodic','SGD','Adaptive','Hybrid'],[[name[k],*map(int,row[['Periodic','OnlineSGD','Adaptive','GuardedHybrid']])] for k,row in a.iterrows()],'lrrrr')
a=pd.read_csv(r/'state_selector.csv');rows=[]
for _,v in a[a.cap==500000].iterrows():rows.append([name[v.domain],int(v.sgd),int(v.arf),int(v.old_gate),int(v.ridge_gate),int(v.oracle)])
table('selector.tex',['History','SGD','ARF','Gate','Ridge','Oracle'],rows,'lrrrrr')
rows=[]
for model,f in [('Residual','residual_aggregate.csv'),('HAT','hat_aggregate.csv')]:
    a=pd.read_csv(r/f)
    for _,v in a[a['mode']=='gate'].iterrows(): rows.append([model,int(v.cap/1000),f'{100*v.mean_rel_sgd:+.2f}',f'{100*v.mean_rel_arf:+.2f}',f'{100*v.worst_rel_best:+.2f}',f'{v.mean_cpu/1000:.2f}'])
table('hybrid.tex',['Gate','Cap','vs. SGD','vs. ARF','Worst','CPU'],rows,'lrrrrr')
# The live table is regenerated from the separately audited measured replay summary.
a=pd.read_csv(r/'live/aggregate.csv');labels={'old_deep':'Recent-error gate','ridge_deep':'Ridge, deepcopy','ridge_pickle':'Ridge, serialization'}
lines=[r'\begin{tabular}{rlrrrrr}',r'\hline',r'Cap & Method & vs SGD & vs ARF & Worst & CPU & Overruns\\',r'\hline']
for _,v in a[a['mode'].isin(labels)].iterrows():
    lines.append(f"{int(v.cap/1000)} & {labels[v['mode']]} & {100*v.mean_vs_sgd:+.2f} & {100*v.mean_vs_arf:+.2f} & {100*v.worst_vs_best:+.2f} & {v.cpu_per_record/1000:.2f} & {int(v.cap_violations)}"+r'\\')
lines += [r'\hline',r'\end{tabular}'];(p/'live.tex').write_text('\n'.join(lines)+'\n')
# Simple validation-selected probability mixture; preserve the source comparisons.
a=pd.read_csv(r/'arf_mix_new/paired.csv');a=a[a.cap==500000].pivot(index='domain',columns='mode',values='errors');table('mixture.tex',['History','SGD','ARF','Mixture'],[[name[k],*map(int,row[['sgd','arf','mix25']])] for k,row in a.iterrows()],'lrrr')
