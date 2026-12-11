"""Read-only audit of pinned historical ZIPs; never run an experiment or edit evidence."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SPECS = {
    'budget': ('89fef057485b998640e14428c0bc1d9bf11bc17911ec146d5a15acb4177a162d', ['domain','mode','delay','stream_id','fold','budget_fraction','policy'], 'fits','budget'),
    'incremental': ('34ae3c4a53fa79f1093a87f15f2720ed9fadd99d87df4d0f21916514521f0011', ['domain','mode','delay','fold','fraction','method'], 'updates','cap'),
    'confirmatory': ('64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13', ['domain','delay','fraction','method','repeat'], 'opportunities','budget'),
}
EXTRA = {'confirmatory-audit':'03c593d41cff5134d05519f5a716aa5779a8b4c367356ba98209c3ec317cf3be', 'complete-manuscript':'47b2a9460630f09fa0186dc861abe2063487411db675fafb7a6385e71a0d416d'}

def checked_zip(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f'Hash mismatch: {path}')
    z = zipfile.ZipFile(path)
    if z.testzip() is not None:
        raise ValueError(f'CRC mismatch: {path}')
    return z

def audit(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name,(digest,key,spent,cap) in SPECS.items():
        with checked_zip(folder/f'driftguard-{name}-evidence.zip',digest) as z:
            d = pd.read_csv(z.open('decisions.csv'),dtype={'prediction':str})
            a = pd.read_csv(z.open('aggregate.csv'))
            assert not d.duplicated(key+['target_block']).any()
            assert (d.target_block-d.latest_label_block-1==d.delay).all()
            assert (d.errors==d.fp+d.fn).all()
            assert (d[['tp','fp','fn','errors',spent,cap]]>=0).all().all()
            g=d.groupby(key,dropna=False)
            assert (g[cap].nunique()==1).all()
            assert (g[spent].sum()==g[cap].first()).all()
            aggkey=[k for k in key if k!='fold']
            recomputed=d.groupby(aggkey)[['errors','tp','fp','fn',spent]].sum().sort_index()
            reported=a.set_index(aggkey)[recomputed.columns].sort_index()
            pd.testing.assert_frame_equal(recomputed,reported,check_dtype=False)
            blocks=d.groupby(aggkey).size().sort_index()
            pd.testing.assert_series_equal(blocks,a.set_index(aggkey).blocks.sort_index(),check_names=False,check_dtype=False)
            den=2*recomputed.tp+recomputed.fp+recomputed.fn
            f1=(2*recomputed.tp/den.replace(0,np.nan)).fillna(0)
            assert np.allclose(f1,a.set_index(aggkey).pooled_f1.sort_index())
            # Equal target IDs and retrospective positive support across policies for a given condition.
            policy='policy' if name=='budget' else 'method'
            compare=[k for k in key if k!=policy]+['target_block']
            assert (d.assign(support=d.tp+d.fn).groupby(compare).support.nunique()==1).all()
            nmethods=d.groupby([k for k in key if k!=policy])[policy].nunique()
            observed=d.groupby(compare)[policy].nunique()
            assert (observed==nmethods.reindex(observed.index.droplevel(-1)).to_numpy()).all()
            if 'prediction' in d:
                assert d.prediction.str.fullmatch('[01]{32}').all()
                assert (d.prediction.str.count('1')==d.tp+d.fp).all()
            if name=='confirmatory':
                assert (d.accepted<=d.opportunities).all()
                assert (d.full_fits<=d.opportunities).all()
                assert (d.sgd_steps<=d.opportunities).all()
                assert (d.training_rows>=32*d.sgd_steps).all()
                for suffix in ['cpu_ms','wall_ms']:
                    stages=d[[f'{s}_{suffix}' for s in ['monitor','adapt','predict']]]
                    assert (stages>=0).all().all()
                    assert np.allclose(stages.sum(axis=1),d[f'total_{suffix}'])
                repeatkey=[k for k in key if k!='repeat']+['target_block']
                assert (d.groupby(repeatkey)[['prediction','choice','training_rows','errors']].nunique()==1).all().all()
                primary=d[(d.delay==1)&np.isclose(d.fraction,.125)&(d.repeat==0)].copy()
                summary=primary.groupby(['domain','method'])[['errors','tp','fp','fn','opportunities','accepted','full_fits','sgd_steps','training_rows']].sum()
                summary.to_csv(out/'primary_reconstructed.csv')
                assert summary.loc[('BikeSharing','GuardedHybrid'),'errors']==2167
                assert summary.loc[('BikeSharing','Periodic'),'errors']==1870
                assert summary.loc[('BikeSharing','OnlineSGD'),'errors']==2948
                # Diagnostic only: age since last accepted change within replay, censored at entry.
                q=d[np.isclose(d.fraction,.125)&(d.repeat==0)].copy().sort_values(['domain','delay','method','target_block'])
                group=['domain','delay','method']
                q['last_update']=q.target_block.where(q.accepted==1).groupby([q[k] for k in group]).ffill()
                q['age']=q.target_block-q.last_update
                q['age_bin']=pd.cut(q.age,[-1,0,4,16,64,np.inf],labels=['0','1-4','5-16','17-64','65+']).astype(object).fillna('entry-censored')
                q['support_bin']=pd.cut(q.tp+q.fn,[-1,0,8,24,31,32],labels=['0','1-8','9-24','25-31','32'])
                for strata,filename in [(['age_bin'],'age.csv'),(['support_bin'],'class_support.csv'),(['choice'],'choice.csv')]:
                    q.groupby(group+strata,observed=True).agg(blocks=('errors','size'),errors=('errors','sum'),mean_errors=('errors','mean'),rows=('training_rows','sum')).reset_index().to_csv(out/filename,index=False)
                # Compare only identical target blocks; subgroup is observed, not causal.
                h=primary[primary.method=='GuardedHybrid'].copy()
                for baseline in ['Periodic','OnlineSGD']:
                    b=primary[primary.method==baseline][['domain','target_block','errors']].rename(columns={'errors':'baseline_errors'})
                    m=h.merge(b,on=['domain','target_block'],validate='one_to_one')
                    m['delta']=m.errors-m.baseline_errors
                    m.groupby(['domain','choice']).agg(blocks=('delta','size'),delta=('delta','sum'),mean_delta=('delta','mean')).reset_index().to_csv(out/f'choice_vs_{baseline}.csv',index=False)
            result[name]={'sha256':digest,'rows':len(d),'quota_groups':len(g),'aggregate_rows':len(a),'status':'pass'}
    for name,digest in EXTRA.items():
        with checked_zip(folder/f'driftguard-{name}.zip',digest) as z:
            result[name]={'sha256':digest,'members':len(z.namelist()),'status':'hash_and_crc_pass'}
    (out/'historical_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('artifact_dir',type=Path);p.add_argument('output_dir',type=Path)
    args=p.parse_args();print(json.dumps(audit(args.artifact_dir,args.output_dir),indent=2))
