"""Protocol 1aff808: new streams; no test selection; exact gradient work."""
import json, hashlib, time, platform
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
W=16; RATES=(.005,.02,.1,.5); METHODS=('SGD','Momentum','AdaGrad','Adam','Agreement','Frozen')
OUT=Path(__file__).resolve().parent

def real(s,period):
    s=s.dropna(); d=np.diff(s.to_numpy()); phase=(s.index.isocalendar().week.to_numpy(dtype=float) if period==52 else s.index.month.to_numpy())*2*np.pi/period
    x=np.column_stack([np.sin(phase[5:]),np.cos(phase[5:])]+[d[4-j:len(d)-j] for j in range(1,5)])
    y=(d[4:]>0).astype(int); assert len(x)==len(y); return x,y

def datasets():
    co=sm.datasets.co2.load_pandas().data.co2; en=sm.datasets.elnino.load_pandas().data
    es=pd.Series(en.iloc[:,1:].to_numpy().ravel(),index=pd.date_range(str(int(en.YEAR.iloc[0]))+'-01-01',periods=len(en)*12,freq='MS'))
    yield 'CO2','real',*real(co,52); yield 'ElNino','real',*real(es,12)
    for fam in ('gradual','abrupt','recurring'):
        for seed in range(4):
            rng=np.random.default_rng(1000+100*('gradual','abrupt','recurring').index(fam)+seed)
            x=rng.normal(size=(4096,6)); t=np.arange(len(x))/len(x)
            angle={'gradual':np.pi*t,'abrupt':np.pi*(t>=.6),'recurring':np.pi*(np.floor(t*6)%2)}[fam]
            p=expit(2*(x[:,0]*np.cos(angle)+x[:,1]*np.sin(angle))+.5*x[:,2]);y=(rng.random(len(x))<p).astype(int)
            yield f'{fam}-{seed}',fam,x,y

def replay(x,y,b0,blocks,delay,method,eta):
    b=b0.copy(); prev=np.zeros_like(b); m=prev.copy(); v=prev.copy(); calls=0
    k=int(.25*len(blocks));slots=set(np.floor((np.arange(k)+.5)*len(blocks)/k).astype(int)) if k else set()
    errors=[]; losses=[]; preds=[]; tick=time.process_time_ns()
    for i,t in enumerate(blocks):
        if i in slots and method!='Frozen':
            j=t-1-delay; a=x[j*W:(j+1)*W]; q=y[j*W:(j+1)*W]
            g=a.T@(expit(a@b)-q)/W+.001*np.r_[b[:-1],0.];calls+=1
            if method=='SGD':u=g
            elif method=='Momentum':m=.9*m+.1*g;u=m/(1-.9**calls)
            elif method=='AdaGrad':v+=g*g;u=g/(np.sqrt(v)+1e-8)
            elif method=='Adam':m=.9*m+.1*g;v=.999*v+.001*g*g;u=(m/(1-.9**calls))/(np.sqrt(v/(1-.999**calls))+1e-8)
            elif method=='Agreement':
                cos=float(g@prev)/(np.linalg.norm(g)*np.linalg.norm(prev)+1e-12) if calls>1 else 0.
                u=(1+.75*np.clip(cos,-1,1))*g;prev=g.copy()
            else:raise ValueError(method)
            b-=eta*u
        a=x[t*W:(t+1)*W];q=y[t*W:(t+1)*W];z=a@b;p=(z>=0).astype(int)
        errors.append(int(np.sum(p!=q)));losses.append(float(np.mean(np.logaddexp(0,z)-q*z)));preds.append(p.tolist())
    cpu=(time.process_time_ns()-tick)/1e6
    assert calls==(0 if method=='Frozen' else k)
    return dict(errors=sum(errors),block_errors=errors,log_loss=float(np.mean(losses)),gradient_calls=calls,rows=calls*W,cpu_ms=cpu,predictions=preds)

def interval(a,b):
    d=np.array(a)-np.array(b);n=len(d);rng=np.random.default_rng(20261215);starts=rng.integers(0,n,size=(5000,int(np.ceil(n/4))));ix=(starts[:,:,None]+np.arange(4))%n
    return np.quantile(d[ix.reshape(5000,-1)[:,:n]].mean(axis=1),[.025,.975]).tolist()

def main():
    rows=[];paired=[];checks=0;prov=[]
    for name,fam,raw,y in datasets():
        n=len(y)//W;a=int(.3*n);b=int(.6*n);x=StandardScaler().fit(raw[:a*W]).transform(raw[:n*W]);x=np.column_stack([x,np.ones(len(x))]);y=y[:n*W]
        model=LogisticRegression(max_iter=1000).fit(x[:a*W,:-1],y[:a*W]);b0=np.r_[model.coef_[0],model.intercept_[0]]
        prov.append(dict(dataset=name,family=fam,rows=len(y),initial_blocks=a,validation_blocks=b-a,holdout_blocks=n-b,sha256=hashlib.sha256(raw[:n*W].tobytes()+y.tobytes()).hexdigest()))
        for delay in (1,2,4):
            val=np.arange(a+delay+1,b);test=np.arange(b+delay+1,n);results={}
            for method in METHODS:
                rates=(0.,) if method=='Frozen' else RATES
                best=min((replay(x,y,b0,val,delay,method,r)['errors'],r) for r in rates);eta=best[1]
                reps=[replay(x,y,b0,test,delay,method,eta) for _ in range(3)];res=reps[0];assert all(z['predictions']==res['predictions'] for z in reps)
                for i in (0,len(test)//2,len(test)-1):
                    yy=y.copy();cut=(test[i]-delay)*W;yy[cut:]=1-yy[cut:];z=replay(x,yy,b0,test,delay,method,eta);assert z['predictions'][i]==res['predictions'][i];checks+=1
                res['cpu_ms']=float(np.median([z['cpu_ms'] for z in reps]));results[method]=res
                rows.append(dict(dataset=name,family=fam,delay=delay,method=method,eta=eta,validation_errors=best[0],test_blocks=len(test),**{k:res[k] for k in ('errors','log_loss','gradient_calls','rows','cpu_ms')}))
            for method in METHODS:
                if method in ('Agreement','Frozen'):continue
                ar=results['Agreement'];br=results[method];paired.append(dict(dataset=name,delay=delay,baseline=method,delta_errors=ar['errors']-br['errors'],ci_errors_per_block=interval(ar['block_errors'],br['block_errors']) if fam=='real' else None))
        print(name,'done',flush=True)
    d=pd.DataFrame(rows);p=d.query('delay==1');base=p[~p.method.isin(['Agreement','Frozen'])].groupby('dataset').errors.min(); cand=p[p.method=='Agreement'].set_index('dataset');delta=cand.errors-base;real_names=['CO2','ElNino'];primary=bool((delta.loc[real_names]<0).all() and delta.drop(real_names).mean()<0)
    result=dict(protocol_commit='1aff808816a0fe600c6445d8154c5acdf779bd7b',primary_success=primary,primary_real_delta_vs_best=delta.loc[real_names].to_dict(),synthetic_mean_delta_vs_best=float(delta.drop(real_names).mean()),causality_checks=checks,provenance=prov,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,statsmodels=statsmodels.__version__,rows=rows,paired=paired)
    (OUT/'fresh_results.json').write_text(json.dumps(result,indent=2)+'\n');d.to_csv(OUT/'fresh_results.csv',index=False);print(p.pivot(index='dataset',columns='method',values='errors').to_string());print('PRIMARY SUCCESS',primary,'SYNTHETIC DELTA',result['synthetic_mean_delta_vs_best'],'CHECKS',checks)
if __name__=='__main__':main()
