"""Independent-route anytime quality baseline, with certified incumbent.
Same graph and physical constraints; no claim that this baseline is novel.
"""
from __future__ import annotations
import pathlib,time,math,json,argparse
import numpy as np
from event_solver import (Route,expand,pad,CRPRConfig,_load_config,load_instance,environment_from_instance,
    validate_save,compute_makespan,sum_of_costs,enhanced_build)
from solver import native_plan
from window_quality import load_routes,collide

def plen(q,xy):
    return float(np.linalg.norm(np.diff(xy[q.ids],axis=0),axis=1).sum())

def optimize_replan(routes,graph,cfg,source_stride,deadline,max_trials=40,seed=0,mode='excess'):
    # Native planner works on 0.25 s grid; output is converted back to
    # fine-grid metadata so both unchanged and replanned routes match.
    xy=graph[0];n=len(routes);stride=round(.25/cfg.dt);rng=np.random.default_rng(seed)
    fine={i:Route(q.ids.copy(),q.ticks.copy()*source_stride,q.samples) for i,q in routes.items()}
    cap=max(int(q.ticks[-1]) for q in fine.values())//stride
    quality=lambda i:plen(fine[i],xy)-np.linalg.norm(xy[i]-xy[n+i])
    order=sorted(fine,key=lambda i:-quality(i)) if mode=='excess' else rng.permutation(n).tolist()
    trials=0;events=[]
    for i in order:
        if trials>=max_trials or time.perf_counter()>deadline-.02:break
        old=fine[i];fixed={j:q for j,q in fine.items() if j!=i}
        # native_plan consumes actual samples only; terminal pruning is off.
        q,_,rc,_=native_plan(graph,i,n,cap,stride,fixed,cfg,min(deadline,time.perf_counter()+.065),sipp=True)
        trials+=1
        if q is None:continue
        new=Route(q.ids,q.ticks*stride,q.samples)
        before,after=plen(old,xy),plen(new,xy)
        if after>before+1e-9 or new.ticks[-1]>old.ticks[-1] or (before-after<1e-6 and new.ticks[-1]==old.ticks[-1]):continue
        # Explicitly screen all pairs under same fine conservative oracle.
        if any(collide(new,r,cfg) for r in fixed.values()):continue
        fine[i]=new;events.append(dict(agent=int(i),saved_m=before-after,saved_s=float(old.ticks[-1]-new.ticks[-1])*cfg.dt))
    return fine,dict(mode=mode,trials=trials,accepted=len(events),events=events)

def standalone(instance,trajectory,output,mode,budget=5.,max_trials=40):
    t=time.perf_counter();deadline=t+budget;d=load_instance(instance);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));env=environment_from_instance(d)
    with np.load(trajectory,allow_pickle=False) as z:
        if str(z['instance_hash'])!=d['instance_hash']:raise ValueError('hash mismatch')
        p=z['paths'];xy,stride,routes=load_routes(z)
    from event_solver import strict_certificate
    if not strict_certificate(p,cfg)['continuous_pair_certificate']:raise ValueError('unsafe parent')
    graph=enhanced_build(env,d['starts'],d['goals'],cfg,.25,.75,'lanes')
    if not np.array_equal(xy,graph[0]):raise ValueError('roadmap mismatch')
    initial=dict(soc_m=sum_of_costs(p),makespan_s=compute_makespan(p,d['goals'],cfg.dt))
    new,metrics=optimize_replan(routes,graph,cfg,stride,min(t+2.,deadline-1.4),max_trials,mode=mode)
    r=dict(instance=pathlib.Path(instance).stem,initial=initial,optimization=metrics,strict_success=False)
    validate_save(new,graph,d,cfg,1,deadline,output,r);r['elapsed_s']=time.perf_counter()-t
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('instance',type=pathlib.Path);a.add_argument('trajectory',type=pathlib.Path);a.add_argument('--output');a.add_argument('--mode',choices=['excess','random'],default='excess');a.add_argument('--budget',type=float,default=5.);a.add_argument('--max-trials',type=int,default=40);x=a.parse_args()
    print(json.dumps(standalone(x.instance,x.trajectory,x.output,x.mode,x.budget,x.max_trials)),flush=True)
