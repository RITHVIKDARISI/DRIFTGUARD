"""Build all revision tables and figures from the saved predictions and decision ledger."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate import DOMAINS,ROOT,OUT,metrics
P=ROOT/'paper'
cnt=pd.read_csv(OUT/'counts.csv')
m=pd.read_csv(OUT/'metrics.csv')
d=pd.read_csv(OUT/'alarms.csv')
cost=pd.read_csv(OUT/'cost.csv')
pred=pd.read_csv(OUT/'predictions.csv')
def tex_table(name,h,rows):
    cols='l'+'r'*(len(h)-1)
    lines=[r'\begin{tabular}{'+cols+'}',r'\hline',' & '.join(h)+r' \\ \hline']
    for r in rows:lines.append(' & '.join(map(str,r))+r' \\')
    lines += [r'\hline\end{tabular}'];(P/(name+'.tex')).write_text('\n'.join(lines))
def fmt(x):return f'{x:.3f}' if np.isfinite(x) else '--'
def interval(a):
    rng=np.random.default_rng(771)
    return np.quantile(rng.choice(a,(5000,len(a))).mean(1),[.025,.975])
rows=[]
for dom,g in cnt.groupby('domain',sort=False):
    rows.append([dom.capitalize(),len(g)]+[f'{g[s+"_pos"].sum()}/{g[s+"_n"].sum()}' for s in ('train','cal','test')])
tex_table('counts',['Stream','Runs','Fit','Calibration','Test'],rows)
rows=[]
for lab in ['Prior','Confidence','DelayedOnly','Current','History','Full','Calibrated','Guarded','Online','NoEDS']:
    g=m.query('model==@lab')
    rows.append([lab]+[fmt(x) for x in g[g.domain.isin(DOMAINS)][['brier','ece','auc','ap']].mean()]+[fmt(g[g.domain==dom].brier.iloc[0]) for dom in ('Electricity','Weather')])
tex_table('risk',['Model','Brier','ECE','AUROC','AP','Elec. Brier','Weather Brier'],rows)
rows=[]
for dom in ['Electricity','Weather']:
    g=pred.query('domain==@dom')
    for lab in ['Prior','Full','Calibrated','Guarded','Online']:
        z=metrics(g.event_next.values,g[lab].values)
        rows.append([dom,lab]+[fmt(z[k]) for k in ['brier','ece','auc','ap']])
tex_table('publicrisk',['Stream','Estimator','Brier','ECE','AUROC','AP'],rows)
rows=[]
for lab in ['Current','History','KS','PSI','EDS','ADWIN','KSWIN']:
    g=d.query('rate==0.05 and model==@lab')
    z=g[g.domain.isin(DOMAINS)].sum(numeric_only=True)
    rows.append([lab,len(g[g.domain.isin(DOMAINS)]),fmt(z.fp/z.neg),int(z.episodes),int(z.early),int(z.post),int(z['miss']),fmt(z.lead_sum/z.early) if z.early else '--',fmt(z.delay_sum/z.post) if z.post else '--'])
tex_table('delay',['Score','Runs','FPR','Epis.','Early','Post','Miss','Lead','Delay'],rows)
rows=[]
for dom in DOMAINS+['Electricity','Weather']:
    q=cnt[cnt.domain==dom]
    a=m[(m.domain==dom)].pivot(index='seed',columns='model',values='brier')
    diff=a.NoEDS-a.Full;ci=interval(diff.values)
    rows.append([dom.capitalize(),f'{q.stationary_alerts.sum()}/{q.stationary_n.sum()}',fmt(diff.mean()),(fmt(ci[0])+', '+fmt(ci[1])) if len(a)>1 else '--'])
tex_table('eds',['Stream','Null alarms / blocks','Brier gain',r'95\% seed interval'],rows)
rows=[]
g=cost.query('cost==0.3 and loss==1 and residual==0.3')
for name,z in g.groupby('policy',sort=False):
    row=[name]
    for dom in ['Synthetic','Electricity','Weather']:
        d0=z[z.domain.isin(DOMAINS)] if dom=='Synthetic' else z[z.domain==dom]
        row.extend([fmt(d0['mean'].mean()),f'{d0.actions.sum()/d0.n.sum():.1%}'.replace('%',r'\%')])
    rows.append(row)
tex_table('policy',['Policy','Synth.','Act','Elec.','Act','Weather','Act'],rows)
ab=m[m.domain.isin(DOMAINS)].pivot_table(index='seed',columns='model',values='brier',aggfunc='mean');delta=ab.NoEDS-ab.Full
print('paired EDS:',delta.mean(),interval(delta),wilcoxon(delta).pvalue)
print('cal minus raw', (ab.Calibrated-ab.Full).mean(),interval((ab.Calibrated-ab.Full).values))
for group,g in pred.groupby(pred.domain.where(~pred.domain.isin(DOMAINS),'Synthetic')):
 print(group,'pooled',metrics(g.event_next.values,g.Calibrated.values))
print(cnt.groupby('domain').agg({'train_pos':['min','max'],'cal_pos':['min','max'],'test_pos':['min','max']}))
print('conditional alarm summary',d.query("rate==.05 and model=='EDS'").groupby('domain')[['early','post','episodes','miss']].sum())
fig,axs=plt.subplots(1,2,figsize=(7,2.65),layout='constrained')
for dom,col in [('Synthetic','#285583'),('Electricity','#a24124'),('Weather','#087966')]:
 g=pred[pred.domain.isin(DOMAINS)] if dom=='Synthetic' else pred[pred.domain==dom]
 for ax,lab in zip(axs,['Full','Calibrated']):
    bins=pd.cut(g[lab],np.linspace(0,1,11),include_lowest=True)
    cal=g.groupby(bins,observed=True).agg(x=(lab,'mean'),y=('event_next','mean'),n=('event_next','size'))
    ax.plot(cal.x,cal.y,'-',linewidth=1,color=col,label=dom);ax.scatter(cal.x,cal.y,s=8+27*cal.n/cal.n.max(),color=col)
for ax,label in zip(axs,['Raw risk','Sigmoid-adjusted risk']):
 ax.plot([0,1],[0,1],':',color='.5');ax.set(xlim=(0,1),ylim=(0,1),xlabel=label,ylabel='Event frequency');ax.grid(alpha=.14)
axs[0].legend(fontsize=7);fig.savefig(P/'reliability.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
for lab in ['History','Current','KS','PSI','EDS']:
 z=d[d.domain.isin(DOMAINS)&(d.model==lab)].groupby('rate').sum(numeric_only=True)
 axs[0].plot(z.fp/z.neg,z.delay_sum/z.post,'o-',label=lab,ms=3)
axs[0].set(xlabel='Realized false-positive fraction',ylabel='Post-onset delay (observations)');axs[0].legend(fontsize=6)
for dom in ['Electricity','Weather']:
 z=cost.query("policy=='Economic' and residual==.3 and domain==@dom").copy();z['ratio']=z.cost/z.loss
 z=z.groupby('ratio').agg({'actions':'sum','n':'sum'});axs[1].plot(z.index,z.actions/z.n,'o-',label=dom,ms=3)
axs[1].set(xscale='log',xlabel='Direct cost / missed-event loss',ylabel='Intervention fraction');axs[1].legend(fontsize=7)
for ax in axs:ax.grid(alpha=.18)
fig.savefig(P/'operating.pdf');plt.close(fig)
