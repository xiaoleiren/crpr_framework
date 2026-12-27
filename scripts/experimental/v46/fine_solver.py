"""Feasible joint seed, then fine-grained dependency-guided schedule compression.
All final primitive ticks use dt directly, not the 0.25 s search discretization.
The final horizon and validation thresholds are unchanged.
"""
from __future__ import annotations
import argparse,ctypes,json,math,pathlib,sys,time,os
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
from horizon_solver import (plan_graph,Route,native_plan,expand,pad,CRPRConfig,_load_config,load_instance,environment_from_instance,
    validate_trajectory,FCLOracle,strict_certificate,compute_makespan,sum_of_costs,enhanced_build,minimum_ticks,restricted_graph,routes_from_joint)
from roadmap_probe import lib,fp
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int

def pair_hit(a,b,cfg,start=0):
    diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    # Prefixes before the earliest changed rest point are identical to
    # the already-certified incumbent. Compare synchronized suffixes only.
    aa=a.samples[min(int(start),len(a.samples)-1):]
    bb=b.samples[min(int(start),len(b.samples)-1):]
    return bool(lib.route_conflict(aa,len(aa),bb,len(bb),diam,cfg.a_max,cfg.dt,25))

def candidate_blockers(routes,i,new,cfg,start=0):
    return [j for j,r in routes.items() if j!=i and pair_hit(new,r,cfg,start)]


def first_conflict(a,b,cfg):
    h=max(len(a.samples),len(b.samples));ix=np.arange(h)
    x=a.samples[np.minimum(ix,len(a.samples)-1)];y=b.samples[np.minimum(ix,len(b.samples)-1)]
    q=x[:-1]-y[:-1];v=x[1:]-y[1:]-q;vv=np.einsum('ij,ij->i',v,v)
    t=np.clip(np.divide(-np.einsum('ij,ij->i',q,v),vv,out=np.zeros_like(vv),where=vv>0),0,1)
    hit=np.flatnonzero(np.einsum('ij,ij->i',q+t[:,None]*v,q+t[:,None]*v)<(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9)**2)
    return int(hit[0]) if len(hit) else h-1

def shift_before(route,delta,latest,graph,cfg):
    # Select sufficient slack in preceding rest-to-rest events. The suffix
    # is advanced by exactly delta; never violate a primitive's minimum time.
    slack=np.diff(route.ticks)-minimum_ticks(graph[0][route.ids[:-1]],graph[0][route.ids[1:]],cfg,1)
    eligible=np.flatnonzero((route.ticks[1:]<=latest+delta)&(slack>0))
    if sum(int(slack[k]) for k in eligible)<delta:return None
    ts=route.ticks.copy();left=delta
    for k in eligible[::-1]:
        v=min(left,int(slack[k]));ts[k+1:]-=v;left-=v
        if not left:break
    return Route(route.ids.copy(),ts,expand(graph[0],route.ids,ts,1,cfg))

def bundle_shift(routes,i,k,delta,graph,cfg,cutoff,max_group=5):
    old=routes[i];ts=old.ticks.copy();ts[k+1:]-=delta
    updates={i:Route(old.ids.copy(),ts,expand(graph[0],old.ids,ts,1,cfg))};changed_start={i:int(old.ticks[k])}
    queue=[i];checks=0;witness=[]
    # Causal closure: recruit a blocker only if an actual swept conflict
    # appears after a proposed event shortening. All recruited robots also
    # shift a feasible preceding event, rather than deleting their paths.
    while queue and time.perf_counter()<cutoff:
        a=queue.pop(0);aa=updates[a]
        for b,oldb in routes.items():
            if b==a:continue
            bb=updates.get(b,oldb);checks+=1
            if not pair_hit(aa,bb,cfg,min(changed_start[a],changed_start.get(b,10**9))):continue
            t=first_conflict(aa,bb,cfg);witness.append((a,b,t))
            if b in updates or len(updates)>=max_group:return None,witness,checks
            moved=shift_before(oldb,delta,t,graph,cfg)
            if moved is None:return None,witness,checks
            updates[b]=moved;changed_start[b]=int(oldb.ticks[np.flatnonzero(oldb.ticks!=moved.ticks)[0]-1]);queue.append(b)
    if queue:return None,witness,checks
    # Verify every changed-versus-current relation again after propagation.
    for a,aa in updates.items():
        for b,oldb in routes.items():
            if b!=a and pair_hit(aa,updates.get(b,oldb),cfg,min(changed_start[a],changed_start.get(b,10**9))):return None,witness,checks
    return updates,witness,checks

def solve(file,seed=0,budget=5.,slot=9,output=None,absolute_deadline=None,progress=None,portfolio=8):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline is not None else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    os.environ['V44_TERMINAL_PRUNE']='0'
    search_stride=round(.25/cfg.dt);bin_s=cfg.dt*search_stride
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s);fine_cap=cap*search_stride
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,'lanes')
    cutoff=deadline-(1.05 if n>=80 else .65)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v46_fine_repair',cap_ticks_fine=fine_cap,portfolio=portfolio,status='failed',strict_success=False)
    # Fixed deterministic seed portfolio (not a statistical repetition).
    # Select the smallest feasible-seed analytic makespan, before repair.
    candidates=[];best=None;seed_budget=min(cutoff,t0+.95)
    for j in range(portfolio):
        if time.perf_counter()>=seed_budget-.01:break
        states,ticks,stats,code=plan_graph(graph,n,cfg,search_stride,slot,cap*2,seed+j,min(.15,max(.001,seed_budget-time.perf_counter())),1,0)
        complete=len(states)>1 and np.array_equal(states[-1],np.arange(n)+n)
        rec=dict(internal_seed=seed+j,simultaneous_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0,complete=bool(complete),code=code)
        if complete:
            durations=minimum_ticks(graph[0][states[:-1]],graph[0][states[1:]],cfg,1).max(1)
            ft=np.r_[0,np.cumsum(durations)].astype(np.int32);rec.update(fine_ticks=int(ft[-1]),coarse_ticks=int(ticks[-1]))
            if best is None or ft[-1]<best[0]:best=(int(ft[-1]),states,ft)
            if ft[-1]<=fine_cap:
                candidates.append(rec);break
        candidates.append(rec)
    r['seed_results']=candidates
    if best is None:r['elapsed_s']=time.perf_counter()-t0;return r
    _,states,ticks=best
    routes=routes_from_joint(graph,states,ticks,cfg,1)
    r['seed_fine_ticks']=int(ticks[-1]);r['seed_late_count']=int(sum(q.ticks[-1]>fine_cap for q in routes.values()))
    # Conservative pair screening of the time-compressed seed before local
    # commits. Whole-agent sweeps/kinematics are still validated at the end.
    initial_cert=strict_certificate(pad([routes[i].samples for i in range(n)]),cfg)
    if not initial_cert['continuous_pair_certificate']:
        r.update(status='compressed_seed_uncertified',elapsed_s=time.perf_counter()-t0);return r
    events=[];block_pressure={};accepted=attempted=0
    # Re-time each spatial route against all current full reservations at
    # a finer 0.05s planning granularity. Preserve primitive geometry.
    for i in sorted(routes,key=lambda i:-routes[i].ticks[-1]):
        if routes[i].ticks[-1]<=fine_cap or time.perf_counter()>cutoff-.07:break
        fixed={j:q for j,q in routes.items() if i!=j};old=routes[i]
        step=5;gr,back=restricted_graph(graph[0],old.ids,cfg,step)
        p,_,code,_=native_plan(gr,0,1,fine_cap//step,step,fixed,cfg,min(cutoff,time.perf_counter()+.09),sipp=True)
        if p is not None:
            ids=back[p.ids];ts=p.ticks*step;new=Route(ids,ts,expand(graph[0],ids,ts,1,cfg));routes[i]=new
        events.append(dict(robot=i,method='fine_fixed_spatial',code=int(code),before=int(old.ticks[-1]),after=int(routes[i].ticks[-1])))
    # Local motion events become independent time decisions: shorten a
    # wait or a stretched move, shift that route's suffix, and accept only
    # if every cross-agent sweep remains collision-free. When blocked,
    # redirect effort to robots that actually prevent shortening.
    rounds=0
    individual_cutoff=min(cutoff-.10,time.perf_counter()+.80)
    while time.perf_counter()<individual_cutoff-.07 and any(q.ticks[-1]>fine_cap for q in routes.values()):
        rounds+=1;gain=0
        order=sorted(routes,key=lambda i:(-int(routes[i].ticks[-1]>fine_cap),-block_pressure.get(i,0),-routes[i].ticks[-1]))
        for i in order:
            if time.perf_counter()>individual_cutoff-.07:break
            old=routes[i]
            if old.ticks[-1]<=fine_cap and block_pressure.get(i,0)==0:continue
            min_step=minimum_ticks(graph[0][old.ids[:-1]],graph[0][old.ids[1:]],cfg,1)
            slack=np.diff(old.ticks)-min_step
            # Longest available slack first; late segment edits alter
            # fewer trajectory events and avoid disturbing the initial flow.
            segs=sorted(np.flatnonzero(slack>=5),key=lambda k:(-int(slack[k]),-int(k)))
            for k in segs[:12]:
                if time.perf_counter()>individual_cutoff-.07:break
                needed=max(1,int(old.ticks[-1]-fine_cap))
                for delta in sorted(set([int(slack[k]),max(1,int(slack[k])//2),min(int(slack[k]),max(5,needed))]),reverse=True):
                    if time.perf_counter()>individual_cutoff-.07:break
                    ts=old.ticks.copy();ts[k+1:]-=delta
                    trial=Route(old.ids.copy(),ts,expand(graph[0],old.ids,ts,1,cfg));attempted+=1
                    blockers=candidate_blockers(routes,i,trial,cfg,int(old.ticks[k]))
                    if not blockers:
                        routes[i]=trial;accepted+=1;gain+=1
                        events.append(dict(robot=i,method='event_compress',primitive=int(k),saved_ticks=int(delta),before=int(old.ticks[-1]),after=int(trial.ticks[-1])))
                        break
                    for j in blockers:block_pressure[j]=block_pressure.get(j,0)+1
                else:continue
                # Refresh slack/duration after accepted edit (one per round).
                if routes[i] is not old:break
        if not gain:break
    bundle_attempts=0;bundle_accepts=0;bundle_events=[]
    # Try the actual dependency-linked set instead of a whole robot route.
    while time.perf_counter()<cutoff-.075 and any(q.ticks[-1]>fine_cap for q in routes.values()):
        gain=False
        critical=sorted([i for i in routes if routes[i].ticks[-1]>fine_cap],key=lambda i:-routes[i].ticks[-1])
        for i in critical:
            old=routes[i];slack=np.diff(old.ticks)-minimum_ticks(graph[0][old.ids[:-1]],graph[0][old.ids[1:]],cfg,1)
            segs=sorted(np.flatnonzero(slack>=8),key=lambda k:(-int(k),-int(slack[k])))
            for k in segs:
                if time.perf_counter()>cutoff-.075:break
                needed=int(old.ticks[-1]-fine_cap)
                for delta in sorted(set([min(int(slack[k]),needed),min(int(slack[k]),50),min(int(slack[k]),20)]),reverse=True):
                    if delta<=0 or time.perf_counter()>cutoff-.075:continue
                    new,witness,checks=bundle_shift(routes,i,int(k),delta,graph,cfg,cutoff-.05)
                    bundle_attempts+=1
                    if new is None:continue
                    routes.update(new);bundle_accepts+=1;gain=True
                    bundle_events.append(dict(robot=i,primitive=int(k),delta=delta,group=list(new),witness=witness,checks=checks,remaining=int(sum(q.ticks[-1]>fine_cap for q in routes.values()))))
                    break
                if gain:break
            if gain:break
        if not gain:break
    r.update(bundle_attempts=bundle_attempts,bundle_accepts=bundle_accepts,bundle_events=bundle_events)
    r.update(events=events,compression_attempts=attempted,compression_accepts=accepted,rounds=rounds,final_fine_ticks=max(int(q.ticks[-1]) for q in routes.values()),
             late_remaining=int(sum(q.ticks[-1]>fine_cap for q in routes.values())),block_pressure={int(k):int(v) for k,v in block_pressure.items()})
    if progress:pathlib.Path(progress).write_text(json.dumps(dict(seed_ticks=r['seed_fine_ticks'],final_ticks=r['final_fine_ticks'],late_remaining=r['late_remaining'])))
    if r['late_remaining']:
        r.update(status='horizon_not_restored',elapsed_s=time.perf_counter()-t0);return r
    p=pad([routes[i].samples for i in range(n)])
    tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);r.update(v);r['independent_validation_s']=time.perf_counter()-tv
    tf=time.perf_counter()
    try:fcl,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
    except TimeoutError:fcl=False;r['validation_timeout']=True
    r['fcl_validation_s']=time.perf_counter()-tf
    tc=time.perf_counter();cert=strict_certificate(p,cfg);r.update(cert);r['continuous_certificate_s']=time.perf_counter()-tc
    good=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
    r.update(fcl_ok=bool(fcl),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
    if output and good:
        off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])]
        np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
                 primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=1,reverse=False)
    r['elapsed_s']=time.perf_counter()-t0;return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('--slot',type=int,default=9);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--portfolio',type=int,default=8);p=a.parse_args()
    print(json.dumps(solve(p.file,p.seed,p.budget,p.slot,p.output,p.absolute_deadline,p.progress,p.portfolio)),flush=True)
