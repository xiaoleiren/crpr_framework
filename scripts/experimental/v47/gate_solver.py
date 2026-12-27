"""V47 asynchronous event search. No change in physical or wall limits."""
from __future__ import annotations
import sys,pathlib,time,math,json,argparse,ctypes
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import (enhanced_build,CRPRConfig,_load_config,load_instance,environment_from_instance,
                    expand,pad,strict_certificate,validate_trajectory,FCLOracle,compute_makespan,sum_of_costs,Route)
from roadmap_probe import fp,ip,lp
native=ctypes.CDLL(str(HERE/'gate_events.so'))
native.event_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,
    ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,
    ctypes.c_int,ctypes.c_int,ctypes.c_int,fp,ctypes.c_int,ip,ip,ip,lp]
native.event_plan.restype=ctypes.c_int
KEYS=['collision_calls','relative_offset_cache_hits','proposals','forced_blockers','rollbacks','events','committed_moves','rejected_moves','goal_displacements','max_simultaneous_goals','best_tick','found','gate_penalties']

def gate_geometry(env,r):
    # Geometric facing parallel wall gaps. Coordinate q is the longitudinal
    # cut axis. Gate direction guides ordering only; exact pair collision
    # checks remain authoritative. Exclude gaps supporting two robust lanes.
    rect=[o for o in env.obstacles if hasattr(o,'xmin')]
    gates=[]
    for q in (0,1):
        span=lambda o,a: (o.xmin,o.xmax) if a==0 else (o.ymin,o.ymax)
        for a in rect:
            for b in rect:
                alo,ahi=span(a,1-q);blo,bhi=span(b,1-q);gap=blo-ahi
                if not (2*r+1e-6<gap<4*r+.05):continue
                l,h=span(a,q);l2,h2=span(b,q);lo=max(l,l2);hi=min(h,h2)
                if hi-lo>.5:gates.append((q,(lo+hi)/2,ahi+r,blo-r))
    return np.ascontiguousarray(np.unique(np.array(gates).reshape(-1,4),axis=0),dtype=np.float64)

def plan(graph,n,cfg,stride,cap,seed,budget,mode,gates):
    ids=np.zeros((n,cap+1),np.int32);ts=ids.copy();counts=np.zeros(n,np.int32);stats=np.zeros(len(KEYS),np.int64)
    rc=native.event_plan(graph[0],len(graph[0]),*graph[1:],n,stride,cap,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,
                         seed,max(1,int(budget*1000)),mode,gates,len(gates),ids.ravel(),ts.ravel(),counts,stats)
    routes={i:Route(ids[i,:k].copy(),ts[i,:k].copy(),expand(graph[0],ids[i,:k],ts[i,:k],stride,cfg)) for i,k in enumerate(counts) if k>=2} if rc==1 else {}
    return routes,dict(zip(KEYS,map(int,stats))),int(rc)

def validate_save(routes,graph,d,cfg,stride,deadline,output,r):
    p=pad([routes[i].samples for i in range(len(routes))]);env=environment_from_instance(d)
    tv=time.perf_counter();v=validate_trajectory(p,d['starts'],d['goals'],env,cfg);r.update(v);r['independent_validation_s']=time.perf_counter()-tv
    tf=time.perf_counter()
    try:fcl,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
    except TimeoutError:fcl=False;r['validation_timeout']=True
    r['fcl_validation_s']=time.perf_counter()-tf
    tc=time.perf_counter();cert=strict_certificate(p,cfg);r.update(cert);r['continuous_certificate_s']=time.perf_counter()-tc
    good=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
    r.update(fcl_ok=bool(fcl),strict_success=good,status='success' if good else 'invalid_or_timeout',
        makespan_s=compute_makespan(p,d['goals'],cfg.dt),soc_m=sum_of_costs(p))
    if good and output:
        off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(len(routes))])]
        np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
            primitive_nodes=np.concatenate([routes[i].ids for i in range(len(routes))]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(len(routes))]),stride=stride,reverse=False)
    return good

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode=0,horizon_factor=1.,tries=3):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=stride*cfg.dt;graph=enhanced_build(env,s,g,cfg,bs,.75,'lanes');gates=gate_geometry(env,cfg.r_agent)
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs);search_cap=math.ceil(cap*horizon_factor)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v47_events',gate_mode=mode,num_gates=len(gates),
           cap_ticks=cap,search_cap=search_cap,status='failed',strict_success=False,events=[])
    cutoff=deadline-(1.05 if n>=80 else .65)
    best=0
    for j in range(tries):
        left=cutoff-time.perf_counter()
        if left<.03:break
        a,stats,rc=plan(graph,n,cfg,stride,search_cap,seed+j,min(left,max(.18,left/(tries-j))),mode,gates)
        best=max(best,stats['max_simultaneous_goals']);r['events'].append(dict(seed=seed+j,rc=rc,stats=stats))
        if progress:pathlib.Path(progress).write_text(json.dumps(dict(simultaneous_goals=best,events=r['events'])))
        if rc==1:
            r['solution_ticks']=max(int(q.ticks[-1]) for q in a.values())
            good=validate_save(a,graph,d,cfg,stride,deadline,output,r)
            r['diagnostic_valid']=good
            if horizon_factor!=1. or r['solution_ticks']>cap:
                r['strict_success']=False;r['status']='relaxed_horizon_diagnostic' if good else r['status']
            break
    r.update(simultaneous_goals=best,elapsed_s=time.perf_counter()-t0)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',type=int,choices=[0,1,2],default=2);a.add_argument('--tries',type=int,default=3);a.add_argument('--horizon-factor',type=float,default=1.);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.horizon_factor,x.tries)),flush=True)
