"""Failure-guided ownership reassignment of certified fixed gate slots.

Swapping owners leaves the set of active gate motion-time primitives exactly
unchanged. Only the two owners' room fragments need recomputation. This is
conditional individual feasibility, not joint MAPF feasibility.
"""
from pathlib import Path
import sys,time,copy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from region_schedule import decompose
from fragments import plan,fast_clash

def swaps(s,i):
    for a,z in enumerate(s['slots'][i]):
        for j,row in enumerate(s['slots']):
            if j==i:continue
            for b,u in enumerate(row):
                if (u['gate'],u['direction'])==(z['gate'],z['direction']):yield a,j,b

def exchanged(s,i,a,j,b):
    w=dict(s);rows=[list(x) for x in s['slots']]
    # 'latest' is owner-dependent relaxed metadata, so do not reuse it as
    # constraint after exchange. decompose performs exact static lower bounds.
    u=dict(rows[i][a]);v=dict(rows[j][b]);u['latest']=v['latest']=10**9
    rows[i][a]=v;rows[j][b]=u;w['slots']=rows
    return w

def conditional(tasks,static,m,g,cfg,stride,deadline,owners=None,limit=.09):
    paths={};fail={};unknown=[]
    for t in tasks:
        if owners is not None and t.owner not in owners:continue
        if time.perf_counter()>deadline-.005:unknown.append(t.key);continue
        q,rc,st,v=plan(g,t,m[5][t.region],static,cfg,stride,min(deadline,time.perf_counter()+limit),back=t.kind in ('approach','transfer'))
        if q is not None:paths[t.key]=q
        elif rc==-1:fail[t.key]=v
        else:unknown.append(t.key)
    return paths,fail,unknown

def improve(s,m,g,n,cap,stride,cfg,deadline,max_swaps=20,initial=None):
    dec=decompose(s,m,g,n,cap,stride,cfg)
    if dec is None:return None
    tasks,transits,anchors=dec;static={**transits,**anchors}
    if initial is None:paths,fail,unknown=conditional(tasks,static,m,g,cfg,stride,deadline)
    else:paths,fail,unknown=initial
    log=[];initial_count=len(fail);initial_unknown=len(unknown);visited=set()
    # First repair only proven conditional failures. Unknown is not UNSAT.
    while fail and not unknown and len(log)<max_swaps and time.perf_counter()<deadline-.03:
        changed=False
        for k,votes in list(fail.items()):
            i=k[1]
            options=list(swaps(s,i))
            # Evidence: consider owners of blocking gate events first.
            rank={}
            for v,weight in votes.items():
                if v[0]=='g':rank[v[1]]=rank.get(v[1],0)+weight
            options.sort(key=lambda x:(-rank.get(x[1],0),
                abs(s['slots'][i][x[0]]['tick']-s['slots'][x[1]][x[2]]['tick']),x))
            for a,j,b in options:
                if time.perf_counter()>deadline-.02:break
                sig=(i,a,j,b,s['slots'][i][a]['tick'],s['slots'][j][b]['tick'])
                if sig in visited:continue
                visited.add(sig)
                w=exchanged(s,i,a,j,b);nd=decompose(w,m,g,n,cap,stride,cfg)
                if nd is None:continue
                nt,ng,na=nd
                # All gate positions and times are unchanged. Only owners i,j
                # see a change in which active pieces are excluded from query.
                pp,ff,uu=conditional(nt,{**ng,**na},m,g,cfg,stride,deadline,{i,j})
                old=sum(x[1] in (i,j) for x in fail)
                accept=not uu and len(ff)<old
                log.append(dict(owner=i,other=j,gate=s['slots'][i][a]['gate'],ticks=[s['slots'][i][a]['tick'],s['slots'][j][b]['tick']],old_failures=old,new_failures=len(ff),unknown=len(uu),accepted=accept))
                if accept:
                    s=w;tasks,transits,anchors=nd
                    paths={x:y for x,y in paths.items() if x[1] not in (i,j)};paths.update(pp)
                    fail={x:y for x,y in fail.items() if x[1] not in (i,j)};fail.update(ff)
                    changed=True;break
                if len(log)>=max_swaps:break
            if changed or len(log)>=max_swaps:break
        if not changed:break
    r=dict(initial_failures=initial_count,initial_unknown=initial_unknown,final_failures=len(fail),final_unknown=len(unknown),accepted=sum(x['accepted'] for x in log),trials=log)
    return s,(tasks,transits,anchors),paths,fail,unknown,r
