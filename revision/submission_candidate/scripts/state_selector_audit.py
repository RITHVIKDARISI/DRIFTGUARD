"""Post-hoc development diagnostic on fixed issued expert predictions, not a deployable cost benchmark."""
import argparse,copy,gzip,hashlib,json,zipfile
from collections import deque
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
W=32
HASHES={'hour.csv':'e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f','elec.csv':'cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff','weather.csv':'3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e'}
def verify(path,expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,str(path)
def data(inputs,archive,datasets):
    for k,v in HASHES.items():verify(inputs/k,v)
    verify(archive,'64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13')
    bike=pd.read_csv(inputs/'hour.csv').sort_values(['dteday','hr'],kind='stable');b=bike[['season','mnth','hr','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed']].copy();b['class']=(bike.cnt>=200).astype(int)
    e=pd.read_csv(inputs/'elec.csv').drop(columns=['nswprice','vicprice']);w=pd.read_csv(inputs/'weather.csv')
    with zipfile.ZipFile(archive) as z:o=pd.read_csv(z.open('occupancy.csv'))
    d={}
    for k,f in [('BikeSharing',b),('Electricity',e),('Weather',w),('Occupancy',o)]:
        n=int(((len(f)-1)//W)*.6)*W;d[k]=(f.iloc[:-1,:-1].to_numpy(float)[:n],f.iloc[1:,-1].to_numpy(int)[:n])
    p=datasets/'sp500.csv.gz';verify(p,'ba241c10ca76383f5b75961e50b8f232939834b9f8e6c3f1bcccb92277be545c');a=pd.read_csv(p);d['SP500Direction']=(a[['AAPL','AMZN','IBM','INTC','JNJ','JPM','KO','MSFT','WMT','XOM']].to_numpy(float),(a.next_day_return.to_numpy(float)>0).astype(int))
    p=datasets/'water-flow.csv';verify(p,'6c84efeb8b148dd2ace656f11f5bd90de22dad014b094e3baafd8dbca69c83dc');a=pd.read_csv(p);v=a['Water flow [l/s]'].to_numpy(float);dates=pd.to_datetime(a.Time,utc=True);xs=[];ys=[]
    for j in range(24,len(v)-1):
        z=v[j-23:j+1];xs.append([v[j],v[j]-v[j-1],v[j]-v[j-6],z.mean(),z.std(),v[j]-z.mean(),np.sin(2*np.pi*dates.iloc[j].hour/24),np.cos(2*np.pi*dates.iloc[j].hour/24)]);ys.append(int(v[j+1]>v[j]))
    d['WaterFlowDirection']=(np.array(xs),np.array(ys));return d

def episode(d,r):
    x,y=d[r['domain']];n=len(y)//W
    if r['domain'] not in ('SP500Direction','WaterFlowDirection'):
        a=int(.6*n)*W;b=int(.75*n)*W;s=slice(a,b) if r['stage']=='validation' else slice(b,None);x=x[s];y=y[s]
    return x[:len(y)//W*W],y[:len(y)//W*W]

def features(steps,y):
    """Only already-arrived labels are used in history. Current paired issued predictions are observable at selection time."""
    h=deque(maxlen=8*W);pending={};out=[];target=[];pair=[]
    for s in steps:
        for j in s['arrived']:
            if j in pending:
                a,b=pending.pop(j);h.append((a!=y[j],b!=y[j],int(y[j])))
        ids=np.array(s['target']);a=np.array(s['linear']);b=np.array(s['shadow']);z=y[ids];p=np.asarray(h,dtype=float).reshape(-1,3)
        def moments(q):
            if len(q)==0:return [0.,0.,0.,0.]
            return [q[:,0].mean(),q[:,1].mean(),(q[:,0]-q[:,1]).mean(),q[:,2].mean()]
        f=[a.mean(),b.mean(),(a!=b).mean(),((a==1)&(b==0)).mean(),((a==0)&(b==1)).mean(),len(h)/(8*W),*moments(p),*moments(p[-W:]),*moments(p[-2*W:])]
        out.append(f);target.append(np.mean((a!=z).astype(int)-(b!=z).astype(int)));pair.append((int((a!=z).sum()),int((b!=z).sum())))
        for j,l,k in zip(ids,a,b):pending[int(j)]=(int(l),int(k))
    return np.asarray(out),np.asarray(target),np.asarray(pair)

def run(inputs,archive,datasets,run_dir,out):
    out.mkdir(parents=True,exist_ok=False);d=data(inputs,archive,datasets);m=json.loads((run_dir/'summary.json').read_text());p=run_dir/'ledgers.jsonl.gz';verify(p,m['ledger_sha256']);recs=[json.loads(s) for s in gzip.open(p,'rt')];assert len(recs)==100
    # Exactly selected gate configuration; all validation/evaluation histories are exposed.
    gate=[z for z in recs if z['summary']['mode']=='gate' and 'rate=32, margin=0.02,' in z['summary']['spec']];assert len(gate)==16
    val=[z for z in gate if z['summary']['stage']=='validation'];ev=[z for z in gate if z['summary']['stage']=='evaluation'];assert len(val)==4 and len(ev)==12
    X=[];Y=[];weights=[];checks=0;rows=[]
    for z in val:
        _,y=episode(d,z['summary']);f,t,pa=features(z['steps'],y);X.append(f);Y.append(t);weights.extend([1/len(t)]*len(t))
    model=make_pipeline(StandardScaler(),Ridge(alpha=10.));model.fit(np.concatenate(X),np.concatenate(Y),ridge__sample_weight=np.array(weights)*len(weights)/4)
    for z in ev:
        r=z['summary'];_,y=episode(d,r);f,t,pa=features(z['steps'],y);assert pa[:,0].sum()==r['linear_errors'] and pa[:,1].sum()==r['shadow_errors'];choose=model.predict(f)>0;old=np.array([s['use'] for s in z['steps']]);assert np.where(old,pa[:,1],pa[:,0]).sum()==r['errors'];mid=len(f)//2;cut=z['steps'][mid]['t'];yy=y.copy();yy[cut*W:]=1-yy[cut*W:];ff,_,_=features(z['steps'],yy);np.testing.assert_array_equal(ff[:mid+1],f[:mid+1]);np.testing.assert_array_equal(model.predict(ff[:mid+1]),model.predict(f[:mid+1]));checks+=1
        ref=[q['summary'] for q in recs if q['summary']['domain']==r['domain'] and q['summary']['stage']=='evaluation' and q['summary']['cap']==r['cap'] and q['summary']['mode']=='arf'];assert len(ref)==1
        errors=int(np.where(choose,pa[:,1],pa[:,0]).sum());rows.append(dict(domain=r['domain'],cap=r['cap'],blocks=len(f),sgd=int(pa[:,0].sum()),hat=int(pa[:,1].sum()),old_gate=r['errors'],ridge_gate=errors,oracle=int(pa.min(axis=1).sum()),arf=ref[0]['errors'],ridge_selected_blocks=int(choose.sum()),ridge_mae=float(np.mean(abs(model.predict(f)-t))),zero_mae=float(np.mean(abs(t))),rel_arf=(ref[0]['errors']-errors)/ref[0]['errors'],rel_sgd=(int(pa[:,0].sum())-errors)/max(1,int(pa[:,0].sum()))))
    df=pd.DataFrame(rows);df.to_csv(out/'selector.csv',index=False);summary={'scope':'retrospective fixed-trace development diagnostic; no refit or live resource measurements; both expert predictions already computed; no independent confirmation','training_blocks':sum(len(a) for a in Y),'causal_prefix_checks':checks,'evaluation_blocks':int(df.blocks.sum()),'source_ledger_sha256':m['ledger_sha256'],'aggregate':df.groupby('cap')[['rel_arf','rel_sgd','ridge_mae','zero_mae']].mean().reset_index().to_dict('records')};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['inputs','archive','datasets','run_dir','out']];a=p.parse_args();run(**vars(a))
