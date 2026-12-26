"""Generate reproducible reviewer-facing summaries from raw benchmark runs.
Clusters: problem instances, not stochastic repetitions.
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def paired_summary(df, arm_a, arm_b, bootstrap=5000):
    df=df.copy()
    # Normalize method names from the benchmark runner.
    df['success']=df['success'].astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0})
    if df.success.isna().any(): raise ValueError('Missing or invalid success flags')
    keys=['env_name','n_agents','instance_id','seed']
    a=df[df.method==arm_a]; b=df[df.method==arm_b]
    m=a.merge(b,on=keys,how='outer',suffixes=('_a','_b'),indicator=True,validate='one_to_one')
    if len(m)==0 or not (m._merge=='both').all():
        raise ValueError('Arms must have identical instance/seed trial keys')
    # Initialization failures may lack hashes, but their outcomes must stay in denominators.
    for hashname in ('instance_hash','warm_start_hash'):
        x,y=hashname+'_a',hashname+'_b'
        if x in m and y in m:
            comparable=m[x].notna()&m[y].notna()
            if not (m.loc[comparable,x]==m.loc[comparable,y]).all():
                raise ValueError(f'Mismatched {hashname}')
    rng=np.random.default_rng(123)
    rows=[]
    for (env,n),g in m.groupby(['env_name','n_agents']):
        d=g.groupby('instance_id')[['success_a','success_b']].mean()
        diff=(d.success_a-d.success_b).to_numpy()
        boot=diff[rng.integers(len(diff),size=(bootstrap,len(diff)))].mean(axis=1)
        rows.append(dict(env_name=env,n_agents=n,n_instances=len(diff),n_paired_runs=len(g),
            success_a=d.success_a.mean(),success_b=d.success_b.mean(),
            paired_difference=diff.mean(),low95=np.quantile(boot,.025) if len(diff)>1 else np.nan,
            high95=np.quantile(boot,.975) if len(diff)>1 else np.nan))
    return pd.DataFrame(rows)

def residual_summary(df):
    good=df[df.success.astype(str).str.lower().isin(['true','1'])]
    rows=[]
    for (method,env,n),g in good.groupby(['method','env_name','n_agents']):
        row=dict(method=method,env_name=env,n_agents=n,accepted_runs=len(g))
        for name in ('speed','acc'):
            agent=name+'_violating_agents';sample=name+'_violating_samples'
            denominator='velocity_samples' if name=='speed' else 'acceleration_samples'
            if agent not in g or sample not in g or denominator not in g:continue
            valid=g[[agent,sample,denominator,'validation_agents']].dropna()
            row[name+'_validated_runs']=len(valid)
            if len(valid):
                row[name+'_run_fraction']=float((valid[agent]>0).mean())
                row[name+'_agent_fraction']=valid[agent].sum()/max(1,valid.validation_agents.sum())
                row[name+'_sample_fraction']=valid[sample].sum()/max(1,valid[denominator].sum())
        for field in ('max_speed_excess_m_s','max_acc_excess_m_s2','max_goal_error_m','max_goal_suffix_error_m'):
            if field in g: row[field]=g[field].max()
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_csv');p.add_argument('--out',required=True)
    p.add_argument('--a',default='CR-PR/full');p.add_argument('--b',default='CR-PR/random_matched')
    a=p.parse_args();df=pd.read_csv(a.raw_csv);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    residual_summary(df).to_csv(out/'residuals.csv',index=False)
    if a.a in df.method.values and a.b in df.method.values:
        paired_summary(df,a.a,a.b).to_csv(out/'paired.csv',index=False)
if __name__=='__main__':main()
