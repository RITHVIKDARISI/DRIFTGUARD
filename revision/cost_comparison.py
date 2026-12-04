"""Add a cost-sensitive delayed-only comparator and summarize cost sensitivity."""
import pandas as pd
import numpy as np
from evaluate import OUT

pred = pd.read_csv(OUT/'predictions.csv')
cost = pd.read_csv(OUT/'cost.csv')
cost = cost[cost.policy!='DelayedRisk']
rows = []
for (domain,seed), g in pred.groupby(['domain','seed']):
    for direct,loss,residual in cost[['cost','loss','residual']].drop_duplicates().itertuples(index=False,name=None):
        act = g.DelayedOnly * loss * (1-residual) > direct
        total = direct*act + g.event_next*loss*np.where(act,residual,1)
        rows.append(dict(domain=domain,seed=seed,policy='DelayedRisk',cost=direct,loss=loss,
                         residual=residual,mean=total.mean(),actions=int(act.sum()),n=len(act)))
# Keep the original replay ledger immutable so repeated processing uses the same input.
extra = pd.DataFrame(rows)
extra.to_csv(OUT/'delayed_risk_cost.csv',index=False)
allcost = pd.concat([cost,extra],ignore_index=True)
allcost['scope'] = allcost.domain.where(allcost.domain.isin(['Weather','Electricity']),'Synthetic')
wide = allcost.pivot_table(index=['scope','cost','loss','residual'],columns='policy',values='mean')
wide.to_csv(OUT/'cost_sensitivity.csv')
print(wide.xs((.3,1,.3),level=('cost','loss','residual'))[['DelayedRisk','Delayed','Economic','OnlineRisk']])
for name,g in wide.groupby(level='scope'):
    diff = (g.Economic-g.DelayedRisk).round(10)
    print(name, 'Economic cheaper/tied/more expensive vs DelayedRisk:', (diff<0).sum(),(diff==0).sum(),(diff>0).sum())
