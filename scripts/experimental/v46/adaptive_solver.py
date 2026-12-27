"""V45 experimental full joint-state search using V44 geometry and validators.
This is a bounded custom search, not the upstream LaCAM/PIBT implementation.
"""
from __future__ import annotations
import sys,pathlib,time,math,json,argparse,ctypes
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import (enhanced_build,CRPRConfig,_load_config,load_instance,environment_from_instance,
                    expand,pad,strict_certificate,validate_trajectory,FCLOracle,compute_makespan,sum_of_costs)
from roadmap_probe import fp,ip,lp
native=ctypes.CDLL(str(HERE/'adaptive.so'))
native.joint_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,
    ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,
    ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ip,ip,lp]
native.joint_plan.restype=ctypes.c_int
STAT_KEYS=['collision_calls','collision_cache_hits','recursive_assignments','forced_blockers','rollbacks','expanded_configurations','generated_successors','duplicate_configurations','goal_displacements_generated','max_simultaneous_goals','stored_configurations','found']
def plan_graph(graph,n,cfg,stride,slot,cap,seed,budget,branches=12,variant=1):
    if slot<3 or cap<slot or branches<1:raise ValueError('invalid search settings')
    nodes=np.zeros((cap+1,n),np.int32);ts=np.zeros(cap+1,np.int32);stats=np.zeros(len(STAT_KEYS),np.int64)
    rc=native.joint_plan(graph[0],len(graph[0]),*graph[1:],n,stride,slot,cap,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,seed,max(1,int(budget*1000)),branches,variant,nodes.ravel(),ts,stats)
    return nodes[:max(0,rc)].copy(),ts[:max(0,rc)].copy(),dict(zip(STAT_KEYS,map(int,stats))),int(rc)

def solve(file,seed=0,budget=5.,slot=9,branches=12,variant=1,graph_kind='lanes',output=None,absolute_deadline=None,progress=None,validation_reserve=None,horizon_factor=1.):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,graph_kind)
    original_cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    cap=math.ceil(original_cap*horizon_factor)
    if horizon_factor<1:raise ValueError("diagnostic factor must be >= 1")
    graph_s=time.perf_counter()-t0
    reserve=validation_reserve if validation_reserve is not None else (.90 if n>=80 else .65)
    states,ticks,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap,seed,max(.001,deadline-reserve-time.perf_counter()),branches,variant)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='adaptive_joint',graph_kind=graph_kind,slot=slot,branches=branches,variant=variant,cap_ticks=cap,original_cap_ticks=original_cap,horizon_factor=horizon_factor,best_prefix_ticks=int(ticks[-1]) if len(ticks) else None,
           graph_s=graph_s,search_s=time.perf_counter()-t0-graph_s,search_stats=stats,native_code=rc,status='failed',strict_success=False,
           simultaneous_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0)
    if progress:pathlib.Path(progress).write_text(json.dumps(dict(simultaneous_goals=r['simultaneous_goals'],stats=stats)))
    if len(states)>=2 and np.array_equal(states[-1],np.arange(n)+n):
        p=pad([expand(graph[0],states[:,i],ticks,stride,cfg) for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);r.update(v);r['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:fcl,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl=False;r['validation_timeout']=True
        r['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);r.update(cert);r['continuous_certificate_s']=time.perf_counter()-tc
        valid=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        good=bool(valid and ticks[-1]<=original_cap and horizon_factor==1.)
        r.update(diagnostic_valid=valid,within_original_motion_horizon=bool(ticks[-1]<=original_cap))
        r.update(fcl_ok=bool(fcl),strict_success=good,status='success' if good else ('relaxed_horizon_diagnostic' if valid else 'invalid_or_timeout'),makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p),steps=len(ticks)-1,solution_ticks=int(ticks[-1]))
        if output and valid:
            off=np.arange(n+1)*len(ticks)
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,primitive_nodes=np.ascontiguousarray(states.T).ravel(),primitive_ticks=np.tile(ticks,n),stride=stride,reverse=False)
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=pathlib.Path);p.add_argument('--seed',type=int,default=0);p.add_argument('--budget',type=float,default=5);p.add_argument('--slot',type=int,default=9);p.add_argument('--branches',type=int,default=1);p.add_argument('--variant',type=int,default=1);p.add_argument('--graph',default='lanes');p.add_argument('--output');p.add_argument('--absolute-deadline',type=float);p.add_argument('--progress');p.add_argument('--horizon-factor',type=float,default=1.)
    a=p.parse_args();print(json.dumps(solve(a.file,a.seed,a.budget,a.slot,a.branches,a.variant,a.graph,a.output,a.absolute_deadline,a.progress,horizon_factor=a.horizon_factor)),flush=True)
