"""Budget-sharing V46 hybrid: cheap compressed joint candidate, then V44.5.
No algorithm is given a second independent five-second budget.
The first stage is deliberately limited; no out-of-horizon candidate
is accepted or retained as a successful answer.
"""
from __future__ import annotations
import argparse,json,math,os,pathlib,sys,time
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v45'))
from horizon_solver import (plan_graph,minimum_ticks,routes_from_joint,pad,enhanced_build,CRPRConfig,_load_config,load_instance,environment_from_instance,
                           validate_trajectory,FCLOracle,strict_certificate,compute_makespan,sum_of_costs)
from solver import solve as reservation_solve

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    os.environ['V44_TERMINAL_PRUNE']='0'
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,'lanes')
    events=[];stage_end=min(t0+.38,deadline-1.2)
    # Fixed portfolio, independent of map and instance. Only inexpensive
    # complete seeds which compress inside the original horizon advance.
    for j in range(4):
        if time.perf_counter()>=stage_end-.01:break
        st,t,stats,rc=plan_graph(graph,n,cfg,stride,9,cap*2,seed+j,min(.12,stage_end-time.perf_counter()),1,0)
        complete=len(st)>1 and np.array_equal(st[-1],np.arange(n)+n)
        e=dict(seed=seed+j,complete=bool(complete),simultaneous_goals=int(np.sum(st[-1]==np.arange(n)+n)) if len(st) else 0,native_code=rc)
        events.append(e)
        if not complete:continue
        ts=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32)
        e['fine_ticks']=int(ts[-1])
        if ts[-1]>cap*stride:continue
        routes=routes_from_joint(graph,st,ts,cfg,1)
        p=pad([routes[i].samples for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);e['validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:fcl,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl=False
        e['fcl_s']=time.perf_counter()-tf
        cert=strict_certificate(p,cfg)
        good=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        e['validated']=good
        if not good:break
        if output:
            off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
                     primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=1,reverse=False)
        return dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],mode='v46_budget_portfolio',selected='joint_compressed',seed=seed,
                    seed_results=events,strict_success=True,status='success',fcl_ok=True,**v,**cert,
                    makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p),elapsed_s=time.perf_counter()-t0,cap_ticks_fine=cap*stride)
    # Full reservation planner still gets the remaining budget and original
    # map, motion horizon and options. No reset of absolute_deadline.
    stage_s=time.perf_counter()-t0
    narrow=str(d['env_name']).lower().startswith('narrow')
    r=reservation_solve(pathlib.Path(file),seed,budget,'cut' if narrow else 'bottleneck',False,0,True,0,output,'lanes',True,deadline,progress,True,narrow)
    r.update(mode='v46_budget_portfolio',selected='reservation_fallback',seed_results=events,first_stage_s=stage_s,elapsed_s=time.perf_counter()-t0)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');p=a.parse_args()
    print(json.dumps(solve(p.file,p.seed,p.budget,p.output,p.absolute_deadline,p.progress)),flush=True)
