"""V46: full joint feasible seed + horizon-restoring asynchronous repair.
Intermediate exploration may use a longer physical horizon; strict success
requires final trajectories within the unchanged V44 original horizon and
the same external compute deadline. No relaxed seed is reported as success.
"""
from __future__ import annotations
import argparse,sys,time,math,pathlib,json,os
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v45'))
from joint_solver import plan_graph
from local_solver import (Route,native_plan,local_plan,expand,pad,CRPRConfig,_load_config,load_instance,environment_from_instance,
                          validate_trajectory,FCLOracle,strict_certificate,compute_makespan,sum_of_costs)
from graph import enhanced_build

def minimum_ticks(x,y,cfg,stride):
    L=np.linalg.norm(x-y,axis=-1)
    v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max))
    T=2*v/cfg.a_max+np.divide(np.maximum(0,L-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    return np.maximum(1,np.ceil(T/(stride*cfg.dt)-1e-12)).astype(np.int32)

def restricted_graph(xy,ids,cfg,stride):
    # A safe spatial route is reused, but waits/timing do not come from the
    # synchronous seed. Duplicate successive node IDs are omitted.
    ids=ids[np.r_[True,ids[1:]!=ids[:-1]]]
    if len(ids)<2:raise ValueError('route needs start and goal nodes')
    m=len(ids);permutation=np.r_[0,m-1,np.arange(1,m-1)];inverse=np.argsort(permutation)
    nodes=np.ascontiguousarray(xy[ids[permutation]])
    pairs=np.stack([inverse[:-1],inverse[1:]],axis=1);pairs=np.concatenate([pairs,pairs[:,::-1]])
    pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
    dur=minimum_ticks(nodes[pairs[:,0]],nodes[pairs[:,1]],cfg,stride)
    off=np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=m))].astype(np.int32)
    return (nodes,off,np.ascontiguousarray(pairs[:,1],dtype=np.int32),np.ascontiguousarray(dur,dtype=np.int32)),ids[permutation]

def routes_from_joint(graph,states,ticks,cfg,stride):
    n=states.shape[1];r={}
    for i in range(n):
        j=len(ticks)-1
        while j>1 and states[j-1,i]==n+i:j-=1
        ids=states[:j+1,i].copy();ts=ticks[:j+1].copy()
        r[i]=Route(ids,ts,expand(graph[0],ids,ts,stride,cfg))
    return r

def solve(file,seed=0,budget=5.,slot=9,graph_kind='lanes',output=None,absolute_deadline=None,progress=None,seed_factor=2.,seed_branches=1):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline is not None else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    os.environ['V44_TERMINAL_PRUNE']='0'
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,graph_kind)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v46_horizon_repair',slot=slot,cap_ticks=cap,seed_horizon_factor=seed_factor,status='failed',strict_success=False)
    cutoff=deadline-(1.05 if n>=80 else .65)
    states,ticks,stats,code=plan_graph(graph,n,cfg,stride,slot,math.ceil(cap*seed_factor),seed,min(.75,max(.001,cutoff-time.perf_counter())),seed_branches,0)
    r.update(seed_stats=stats,initial_joint_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0,seed_code=code)
    if len(states)<2 or not np.array_equal(states[-1],np.arange(n)+n):
        r['elapsed_s']=time.perf_counter()-t0;return r
    r['seed_ticks']=int(ticks[-1])
    # Compress entire synchronized steps uniformly, retaining analytic
    # rest-to-rest profiles and the original relative geometric timing.
    steps=minimum_ticks(graph[0][states[:-1]],graph[0][states[1:]],cfg,stride).max(axis=1)
    assert np.all(steps<=np.diff(ticks))
    compressed=np.r_[0,np.cumsum(steps)].astype(np.int32)
    routes=routes_from_joint(graph,states,compressed,cfg,stride)
    r.update(compressed_ticks=int(compressed[-1]),late_after_compression=int(sum(route.ticks[-1]>cap for route in routes.values())))
    logs=[]
    # Asynchronous fixed-spatial-route repair first; if that fails, allow
    # changing the spatial route, always against all other full reservations.
    while time.perf_counter()<cutoff-.035:
        late=sorted((i for i in routes if routes[i].ticks[-1]>cap),key=lambda i:-routes[i].ticks[-1])
        if not late:break
        gain=False
        for i in late:
            if time.perf_counter()>=cutoff-.035:break
            fixed={j:route for j,route in routes.items() if j!=i};old=routes[i]
            gr,back=restricted_graph(graph[0],old.ids,cfg,stride)
            p,_,status,_=native_plan(gr,0,1,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+.12),sipp=True)
            how='fixed_spatial'
            if p is not None:
                ids=back[p.ids];p=Route(ids,p.ticks,expand(graph[0],ids,p.ticks,stride,cfg))
            elif time.perf_counter()<cutoff-.035:
                p,_,status,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+.18),sipp=True);how='spatial_replan'
            logs.append(dict(robot=i,method=how,before_ticks=int(old.ticks[-1]),after_ticks=int(p.ticks[-1]) if p is not None else None,status=int(status)))
            if p is not None:
                routes[i]=p;gain=True
        if not gain:break
    # If late agents cannot be retimed independently, replan them jointly
    # as a group, optionally recruiting exact external conflict witnesses.
    late=[i for i in routes if routes[i].ticks[-1]>cap]
    group=late.copy();group_events=[]
    while group and len(group)<=12 and time.perf_counter()<cutoff-.10:
        fixed={j:q for j,q in routes.items() if j not in group}
        before=time.perf_counter()
        new,st=local_plan(graph,group,n,fixed,cfg,stride,slot,cap,seed+len(group_events)+1,min(.55,cutoff-time.perf_counter()),24,1)
        group_events.append(dict(group=group.copy(),stats=st,elapsed_s=time.perf_counter()-before,success=new is not None))
        if new is not None:
            routes={**fixed,**new};break
        witness=sorted(st.get('external_witness_votes',{}),key=lambda j:-st['external_witness_votes'][j])
        extra=[j for j in witness if j not in group][:2]
        if not extra:break
        group+=extra
    r['group_repair_events']=group_events
    r.update(repair_events=logs,final_ticks=max(int(route.ticks[-1]) for route in routes.values()),late_remaining=int(sum(route.ticks[-1]>cap for route in routes.values())))
    if progress:pathlib.Path(progress).write_text(json.dumps(dict(seed_ticks=r['seed_ticks'],final_ticks=r['final_ticks'],late_remaining=r['late_remaining'])))
    if r['late_remaining']:
        r['elapsed_s']=time.perf_counter()-t0;r['status']='horizon_not_restored';return r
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
                 primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=stride,reverse=False)
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('--slot',type=int,default=9);a.add_argument('--graph',default='lanes');a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--seed-factor',type=float,default=2.);a.add_argument('--seed-branches',type=int,default=1)
    p=a.parse_args();print(json.dumps(solve(p.file,p.seed,p.budget,p.slot,p.graph,p.output,p.absolute_deadline,p.progress,p.seed_factor,p.seed_branches)),flush=True)
