"""Event-closure quality optimization via exact finite candidate compatibility.

For a target H-1, an agent finishing after the target MUST change a wait.
Other agents may keep their path or remove one tick of wait. This builds a
transactional group of coordinated timing shifts. A full compatible choice
is necessary, and the original incumbent survives every failure. It is a
finite candidate test, not a proof of schedule optimality or infeasibility.
"""
from __future__ import annotations
import pathlib,time,json,argparse
import numpy as np
from wait_compression import (Pool,Route,advance_wait,waits,metrics,load_routes,CRPRConfig,_load_config,
                               load_instance,validate_save,independent_audit)

def add_wait(q,k,delta,xy,stride,cfg):
    # A rest anchor can legally hold, then move the unchanged suffix.
    if k>=len(q.ids)-1 or delta<=0:return None
    ids=np.insert(q.ids,k+1,q.ids[k]);ts=np.insert(q.ticks,k+1,q.ticks[k]+delta);ts[k+2:]+=delta
    from wait_compression import expand
    return Route(ids.astype(np.int32),ts.astype(np.int32),expand(xy,ids,ts,stride,cfg))

def richer_candidates(q,target,xy,stride,cfg):
    # Enumerate more substantial wait shifts only for actual finite-pool
    # missing owners and their compatible-assignment blockers.
    ws=sorted(waits(q),reverse=True)
    for d,k in ws[:5]:
        for delta in dict.fromkeys((min(2,d),min(4,d),min(8,d),d)):
            new=advance_wait(q,k,delta,xy,stride,cfg)
            if new is not None and new.ticks[-1]<=target:yield new
    slack=target-int(q.ticks[-1])
    if slack>0:
        for k in dict.fromkeys((0,len(q.ids)//2,len(q.ids)-2)):
            for delta in dict.fromkeys((1,min(4,slack))):
                new=add_wait(q,k,delta,xy,stride,cfg)
                if new is not None:yield new
    # Transfer part of a wait to another rest anchor while retaining required
    # end-time reduction; this changes local traffic order without route changes.
    for d,k in ws[:2]:
        delta=min(4,d);new=advance_wait(q,k,delta,xy,stride,cfg)
        if new is None:continue
        room=target-int(new.ticks[-1])
        if room<=0:continue
        for j in dict.fromkeys((0,len(new.ids)//2,len(new.ids)-2)):
            moved=add_wait(new,j,min(delta,room),xy,stride,cfg)
            if moved is not None:yield moved

def reduce_one(routes,xy,stride,cfg,deadline,max_variants=3,rich=False):
    n=len(routes);H=max(int(q.ticks[-1]) for q in routes.values());target=H-1
    pool=Pool(n,cfg,stride);incumbent={};required=[];counts=[]
    # First build one candidate for each owner, excluding any overlong original.
    # Alternative owners may unchanged; no owner may be dropped in accepted solution.
    for i,q in routes.items():
        if time.perf_counter()>deadline-.15:return None,dict(status='BUILD_TIMEOUT',target_ticks=target,columns=len(pool.routes))
        allowed=[]
        if q.ticks[-1]<=target:allowed.append(q)
        else:required.append(int(i))
        ws=waits(q)
        # Spread alternatives between earliest, latest, and largest wait.
        indices=list(dict.fromkeys(([ws[0][1],ws[-1][1],max(ws)[1]] if ws else [])+[k for _,k in sorted(ws,reverse=True)]))[:max_variants]
        for k in indices:
            p=advance_wait(q,k,1,xy,stride,cfg)
            if p is not None and p.ticks[-1]<=target:allowed.append(p)
        if not allowed:return None,dict(status='NO_COLUMN',target_ticks=target,required=required,agent=int(i))
        counts.append(len(allowed))
        for p in allowed:
            if time.perf_counter()>deadline-.15:return None,dict(status='BUILD_TIMEOUT',target_ticks=target,columns=len(pool.routes))
            idx=pool.add(i,p)
            if p is q:incumbent[i]=idx
    left=deadline-time.perf_counter()-.05
    if left<=0:return None,dict(status='BUILD_TIMEOUT',target_ticks=target,columns=len(pool.routes))
    ans,log=pool.select(min(left,.45) if rich else left,incumbent,0)
    stages=[dict(log)];expanded=set()
    for iteration in range(4 if rich else 0):
        if len(ans)==n or time.perf_counter()>deadline-.25:break
        selected=set(ans.values());focus=set(range(n))-set(ans)
        for i in list(focus):
            for k in sorted(pool.by[i],key=lambda k:len(pool.adj[k]&selected))[:2]:
                focus.update(pool.owner[j] for j in pool.adj[k]&selected)
        focus=sorted(focus-expanded);expanded.update(focus)
        if not focus:break
        for i in focus:
            for col in richer_candidates(routes[i],target,xy,stride,cfg):
                if time.perf_counter()>deadline-.20:break
                pool.add(i,col)
            if time.perf_counter()>deadline-.20:break
        left=deadline-time.perf_counter()-.05
        if left<=0:break
        ans,log=pool.select(min(left,.5),ans,iteration+1);stages.append(dict(log,expanded_owners=focus))
    log.update(target_ticks=target,required=required,owner_columns=counts,stages=stages)
    if len(ans)!=n:return None,log
    result={i:pool.routes[k] for i,k in ans.items()}
    log['changed']=[int(i) for i in result if result[i] is not routes[i]]
    assert max(int(q.ticks[-1]) for q in result.values())<=target
    return result,log

def reduce(routes,xy,stride,cfg,deadline,max_steps=10,rich=False):
    original=metrics(routes,stride,cfg);logs=[];commits=0
    for _ in range(max_steps):
        if time.perf_counter()>=deadline-.15:break
        candidate,log=reduce_one(routes,xy,stride,cfg,deadline,rich=rich);logs.append(log)
        if candidate is None:break
        routes=candidate;commits+=1
    return routes,dict(before=original,after=metrics(routes,stride,cfg),commits=commits,steps=logs)

def run(instance,trajectory,output,budget,rich=False):
    parent=independent_audit(instance,trajectory)
    if not parent['strict_audit_pass']:raise ValueError('parent failed strict audit')
    t=time.perf_counter();deadline=t+budget;d=load_instance(instance);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    with np.load(trajectory,allow_pickle=False) as z:xy,stride,routes=load_routes(z)
    out,summary=reduce(routes,xy,stride,cfg,deadline-1.0,rich=rich)
    r={'instance':pathlib.Path(instance).stem,'parent':pathlib.Path(trajectory).name,'parent_audit':parent,'quality':summary,'strict_success':False,'mode':'closure_rich' if rich else 'closure','quality_wall_budget_s':budget}
    validate_save(out,(xy,),d,cfg,stride,deadline,output,r)
    r['external_audit']=independent_audit(instance,output) if r['strict_success'] else None
    r['quality_elapsed_s']=time.perf_counter()-t
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('trajectory');p.add_argument('output');p.add_argument('--budget',type=float,default=8.);p.add_argument('--rich',action='store_true');a=p.parse_args();print(json.dumps(run(a.instance,a.trajectory,a.output,a.budget,a.rich)),flush=True)
