"""Offline fixed-reservation counterfactuals. Irreducible owner core is
conditional on the finite roadmap, horizon, direction and collision oracle.
Unknown/timeouts are not UNSAT. Removing an owner from a *reduced core*
is different from removing it from the original reservations.
"""
import argparse,json,time,pathlib
import numpy as np
from witness_solver import (initialize, Pool, native_plan, soft_proposal,
    actual_blockers, ReverseReservationCache,reverse_graph)
def shrink_core(keys,query,rank=None):
    keys=list(keys);calls=0
    def q(s):
        nonlocal calls
        calls+=1;return query(s)
    if q(keys)!=-1:return dict(status='not_proven_infeasible',calls=calls)
    if q([])<=0:return dict(status='empty_not_proven_feasible',calls=calls)
    core=keys.copy()
    for i in sorted(keys,key=lambda j:(0 if rank is None else rank[j],j)):
        trial=[j for j in core if j!=i]
        if q(trial)==-1:core=trial
    checks={i:q([j for j in core if j!=i]) for i in core}
    verified=all(x>0 for x in checks.values())
    return dict(status='irreducible' if verified else 'unverified',core=core,checks=checks,calls=calls)

def probe(file,limit=2,query_budget=.30):
    d,cfg,g,cap,stride,cut,order,score=initialize(file,'lanes');n=len(order)
    routes={};pair=Pool(n,cfg,stride);failures=[];records=[]
    rgraph,perm=reverse_graph(g,n);rev=ReverseReservationCache(g,rgraph,perm,cap,stride,cfg)
    for t,i in enumerate(order):
        backwards=t%4==3
        def plan(fixed,limit=query_budget):
            dl=time.perf_counter()+limit
            if backwards:return rev.plan(i,n,fixed,dl)
            return native_plan(g,i,n,cap,stride,fixed,cfg,dl,sipp=True)
        p,st,rc,v=plan(routes)
        if p is not None:routes[i]=p;continue
        failures.append(dict(agent=int(i),rc=int(rc),reason=int(st[4]),expanded=int(st[0]),fixed=len(routes),reverse=backwards))
        if rc!=-1 or len(records)>=limit or len(routes)<5:continue
        fixed=routes.copy();keys=list(fixed);votes={j:int(x) for j,x in zip(keys,v)}
        def query(s):return int(plan({j:fixed[j] for j in s})[2])
        start=time.perf_counter()
        core=shrink_core(keys,query,votes)
        out=dict(agent=int(i),fixed=len(keys),reverse=backwards,votes=votes,core=core)
        if 'core' in core:
            c=core['core'];top=sorted(keys,key=lambda j:(-votes[j],j))[:len(c)]
            out['vote_top_overlap']=len(set(top)&set(c))
            # Full set single-deletion test, NOT reduced core tautology.
            out['single_release_full']={int(j):query([a for a in keys if a!=j]) for j in c}
            p0,_,rc0,_=plan({a:fixed[a] for a in keys if a not in c})
            out['remove_core_from_full_rc']=int(rc0)
            if p0 is not None:out['hard_release_witness']=actual_blockers(p0,fixed,pair)
        sp,sr,ss=soft_proposal(g,i,n,cap,stride,fixed,cfg,time.perf_counter()+query_budget,[1.]*len(keys))
        out.update(soft_rc=sr,soft_expanded=int(ss[0]),soft_witness=actual_blockers(sp,fixed,pair) if sp is not None else None,diagnostic_s=time.perf_counter()-start)
        records.append(out)
    return dict(instance=pathlib.Path(file).stem,hash=d['instance_hash'],planned=len(routes),first_failures=failures,records=records,query_budget=query_budget)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--limit',type=int,default=2);p.add_argument('--query-budget',type=float,default=.3);a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:
        for file in a.files:
            r=probe(file,a.limit,a.query_budget);f.write(json.dumps(r)+'\n');f.flush()
            print(r['instance'],r['planned'],[(x['core']['status'],len(x['core'].get('core',[])),x.get('vote_top_overlap'),None if x['soft_witness'] is None else len(x['soft_witness'])) for x in r['records']],flush=True)
