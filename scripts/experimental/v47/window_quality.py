"""Certified-incumbent, time-local shortcut optimization.

Every candidate preserves rest anchors and interior window timing; goal
suffixes may arrive earlier but then reserve the goal through all future time.
Only exact continuous static clearance and conservative pair certificates
permit a commit. Full FCL + independent primitive audit still required.
"""
from __future__ import annotations
import sys,pathlib,time,math,json,argparse,ctypes,heapq
import numpy as np
from event_solver import (Route,expand,pad,CRPRConfig,_load_config,load_instance,
    environment_from_instance,validate_save,compute_makespan,sum_of_costs)
from roadmap_probe import clearance,lib,fp
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int

def min_bins(a,b,cfg,stride):
    L=float(np.linalg.norm(b-a));v=min(cfg.v_max,math.sqrt(cfg.a_max*L))
    T=2*v/cfg.a_max+max(0.,L-v*v/cfg.a_max)/v if v else 0.
    return max(1,math.ceil(T/(cfg.dt*stride)-1e-12))

def windows(r,xy,cfg,stride,limit=14):
    x=xy[r.ids];dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    out=[]
    for a in range(len(x)-1):
        for b in range(a+1,min(len(x),a+limit+1)):
            save=dist[b]-dist[a]-float(np.linalg.norm(x[a]-x[b]))
            timegain=int(r.ticks[b]-r.ticks[a])-min_bins(x[a],x[b],cfg,stride) if b==len(x)-1 else 0
            if save>1e-5 or timegain>0:
                out.append((float(save)+.08*max(0,timegain)*cfg.dt*stride,a,b,float(save)))
    return sorted(out,reverse=True)

def make_candidate(r,xy,cfg,stride,env,a,b):
    old_t=int(r.ticks[b]);start=int(r.ticks[a]);u,v=r.ids[a],r.ids[b]
    mind=min_bins(xy[u],xy[v],cfg,stride)
    if not clearance(xy[u:u+1],xy[v:v+1],env,cfg.r_agent)[0] or start+mind>old_t:return None
    # All internal rest states after the changed window are unchanged.
    finish=start+mind if b==len(r.ids)-1 else old_t
    ids=np.r_[r.ids[:a+1],r.ids[b:]].astype(np.int32)
    ts=np.r_[r.ticks[:a+1],r.ticks[b:]].astype(np.int32);ts[a+1]=finish
    if len(ids)==len(r.ids) and np.array_equal(ts,r.ticks):return None
    return Route(ids,ts,expand(xy,ids,ts,stride,cfg)),start*stride,(old_t*stride if b<len(r.ids)-1 else None)

def interval(p,start,end):
    # Inclusive fine-grid sample range. Hold final position implicitly.
    if end is None:return p[min(start,len(p)-1):]
    if end<len(p):return p[min(start,len(p)-1):end+1]
    a=p[min(start,len(p)-1):]
    return np.ascontiguousarray(np.r_[a,np.repeat(p[-1:],max(0,end-start+1-len(a)),axis=0)])

def collide(a,b,cfg,start=0,end=None):
    x=interval(a.samples,start,end);y=interval(b.samples,start,end)
    if not len(x) or not len(y):raise ValueError('empty collision interval')
    diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    return bool(lib.route_conflict(x,len(x),y,len(y),diam,cfg.a_max,cfg.dt,25))

def blocked(routes,i,c,cfg,ignore=()):
    q,start,end=c
    return [j for j,r in routes.items() if j!=i and j not in ignore and collide(q,r,cfg,start,end)]

def optimize(routes,xy,cfg,stride,env,deadline,max_trials=250,mode='causal',seed=0):
    routes=routes.copy();rng=np.random.default_rng(seed);versions={i:0 for i in routes};heap=[];serial=0
    def push(i):
        nonlocal serial
        for score,a,b,save in windows(routes[i],xy,cfg,stride):
            serial+=1;key=-score if mode!='random' else float(rng.random())
            heapq.heappush(heap,(key,serial,i,versions[i],a,b,save))
    for i in routes:push(i)
    trials=accepted=joint=blocked_count=0;events=[]
    while heap and trials<max_trials and time.perf_counter()<deadline:
        _,_,i,v,a,b,save=heapq.heappop(heap)
        if v!=versions[i]:continue
        trials+=1;c=make_candidate(routes[i],xy,cfg,stride,env,a,b)
        if c is None:continue
        hits=blocked(routes,i,c,cfg)
        if not hits:
            routes[i]=c[0];versions[i]+=1;push(i);accepted+=1;events.append(dict(agents=[int(i)],saved_m=save))
            continue
        blocked_count+=1
        # A rejected shortcut supplies a precise temporal dependency.
        # Test a second geometrically valid window on that actual blocker.
        # No change is committed unless both candidates jointly pass all
        # affected pair checks; time-local anchors remain unchanged.
        if mode!='causal' or len(hits)!=1:continue
        j=hits[0];r=routes[j];start=c[1];end=c[2]
        for _,aa,bb,sv in windows(r,xy,cfg,stride)[:50]:
            if trials>=max_trials or time.perf_counter()>=deadline:break
            if r.ticks[bb]*stride<start or (end is not None and r.ticks[aa]*stride>end):continue
            trials+=1;bcan=make_candidate(r,xy,cfg,stride,env,aa,bb)
            if bcan is None:continue
            if blocked(routes,j,bcan,cfg,ignore=(i,)):continue
            if collide(c[0],bcan[0],cfg):continue
            routes[i]=c[0];routes[j]=bcan[0]
            for k in (i,j):versions[k]+=1;push(k)
            accepted+=2;joint+=1;events.append(dict(agents=[int(i),int(j)],saved_m=save+sv));break
    return routes,dict(mode=mode,trials=trials,accepted_windows=accepted,joint_commits=joint,blocked=blocked_count,events=events)

def load_routes(z):
    xy=z['nodes'];stride=int(z['stride']);off=z['primitive_offsets'];ids=z['primitive_nodes'];ts=z['primitive_ticks']
    if bool(z['reverse']):raise ValueError('reverse artifact unsupported')
    p=z['paths'];return xy,stride,{i:Route(ids[off[i]:off[i+1]].copy(),ts[off[i]:off[i+1]].copy(),np.ascontiguousarray(p[i,:int(ts[off[i+1]-1])*stride+1])) for i in range(len(off)-1)}

def standalone(instance,trajectory,output,mode,budget=5.,max_trials=250,seed=0):
    t=time.perf_counter();deadline=t+budget;d=load_instance(instance);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));env=environment_from_instance(d)
    with np.load(trajectory,allow_pickle=False) as z:
        if str(z['instance_hash'])!=d['instance_hash']:raise ValueError('hash mismatch')
        p=z['paths'];xy,stride,routes=load_routes(z)
    # For this development ablation, parents are independently audited,
    # but recheck the initial sample-level conservative certificate.
    from event_solver import strict_certificate
    if not strict_certificate(p,cfg)['continuous_pair_certificate']:raise ValueError('unsafe parent')
    initial=dict(soc_m=sum_of_costs(p),makespan_s=compute_makespan(p,d['goals'],cfg.dt))
    new,metrics=optimize(routes,xy,cfg,stride,env,min(t+2.,deadline-1.4),max_trials,mode,seed)
    r=dict(instance=pathlib.Path(instance).stem,initial=initial,optimization=metrics,strict_success=False)
    validate_save(new,(xy,),d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('instance',type=pathlib.Path);a.add_argument('trajectory',type=pathlib.Path);a.add_argument('--output');a.add_argument('--mode',choices=['causal','greedy','random'],default='causal');a.add_argument('--budget',type=float,default=5.);a.add_argument('--max-trials',type=int,default=250);a.add_argument('--seed',type=int,default=0);x=a.parse_args()
    print(json.dumps(standalone(x.instance,x.trajectory,x.output,x.mode,x.budget,x.max_trials,x.seed)),flush=True)
