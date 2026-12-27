"""V46: combine V44 partial reservation planner with bounded local joint search.
All changed trajectories in a successful local group are generated jointly;
other agents retain their fixed trajectories. Every candidate is validated by the
existing strict whole-trajectory validator before time-budget success.
"""
from __future__ import annotations
import argparse,ctypes,json,math,pathlib,sys,time
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v44'))
from roadmap_probe import fp,ip,lp
from warmstart import (Route,solve as warm_solve,native_plan,CRPRConfig,_load_config,
    load_instance,environment_from_instance,expand,pad,validate_trajectory,
    FCLOracle,strict_certificate,compute_makespan,sum_of_costs)
lib=ctypes.CDLL(str(HERE/'local_joint.so'))
Pointer=ctypes.POINTER(ctypes.c_double)
lib.joint_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,
    ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,
    ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(Pointer),ctypes.c_int,ip,ip,ip,ip,lp]
lib.joint_plan.restype=ctypes.c_int
STATS=['collision_calls','collision_cache_hits','recursive_assignments','forced_blockers','rollbacks','expanded_configurations',
       'generated_successors','duplicates','goal_displacements_generated','max_simultaneous_local_goals','stored_configurations','found','external_checks','external_cache_hits']

def remap_graph(graph,group,n):
    xy,off,nb,du=graph
    front=list(group)+[n+i for i in group]
    present=set(front);order=np.array(front+[i for i in range(len(xy)) if i not in present],np.int32)
    inv=np.argsort(order).astype(np.int32)
    src=np.repeat(np.arange(len(xy)),np.diff(off));pairs=np.stack([inv[src],inv[nb]],axis=1)
    idx=np.lexsort((pairs[:,1],pairs[:,0]));pairs=pairs[idx]
    off2=np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=len(xy)))].astype(np.int32)
    return (np.ascontiguousarray(xy[order]),off2,np.ascontiguousarray(pairs[:,1],dtype=np.int32),np.ascontiguousarray(du[idx],dtype=np.int32)),order

def local_plan(graph,group,n,fixed,cfg,stride,slot,cap,seed,budget,branches=16,variant=1):
    g,order=remap_graph(graph,group,n);m=len(group)
    samples=[r.samples for r in fixed.values()]
    lengths=np.array([len(p) for p in samples],np.int32)
    res=(Pointer*len(samples))(*(p.ctypes.data_as(Pointer) for p in samples))
    states=np.zeros((cap+1,m),np.int32);ticks=np.zeros(cap+1,np.int32);stats=np.zeros(len(STATS),np.int64);ext_votes=np.zeros(len(samples),np.int32)
    rc=lib.joint_plan(g[0],len(g[0]),*g[1:],m,stride,slot,cap,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,seed,max(1,int(budget*1000)),branches,variant,res,len(samples),lengths,ext_votes,states.ravel(),ticks,stats)
    status=dict(zip(STATS,map(int,stats)));status['code']=int(rc);status['external_witness_votes']={int(j):int(v) for j,v in zip(fixed,ext_votes) if v>0}
    if rc<2 or not status['found'] or not np.array_equal(states[rc-1],np.arange(m)+m):
        return None,status
    routes={}
    for k,i in enumerate(group):
        ids=order[states[:rc,k]].copy();ts=ticks[:rc].copy()
        routes[i]=Route(ids,ts,expand(graph[0],ids,ts,stride,cfg))
    return routes,status

def solve(file,seed=0,budget=5.,slot=9,branches=16,variant=1,graph_kind='lanes',output=None,absolute_deadline=None,progress=None,warm_fraction=.48,group_cap=7):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline is not None else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    reserve=.90 if n>=80 else .65;cutoff=deadline-reserve
    warm_end=min(cutoff-.02,t0+(deadline-t0)*warm_fraction)
    narrow=str(d['env_name']).lower().startswith('narrow')
    graph,routes,memory,warm,cfg=warm_solve(pathlib.Path(file),seed,budget,'cut' if narrow else 'bottleneck',False,0,True,0,None,graph_kind,True,deadline,None,True,narrow,partial_only=True,cutoff_override=warm_end)
    warm_count=len(routes);warm_s=time.perf_counter()-t0
    events=[];rng=np.random.default_rng(seed);attempts=0;blocked_attempts={};joint_gains=0;local_witness={};used_groups=set()
    while len(routes)<n and time.perf_counter()<cutoff-.07:
        missing=[i for i in range(n) if i not in routes]
        # Prioritize untried missing agents; only use current failure's
        # blocker evidence after regenerating it against the current plan.
        missing.sort(key=lambda i:(blocked_attempts.get(i,0),-sum(memory.get(i,{}).values()),i))
        i=missing[0];attempts+=1;blocked_attempts[i]=blocked_attempts.get(i,0)+1
        keys=list(routes);p,_,code,votes=native_plan(graph,i,n,cap,stride,routes,cfg,min(cutoff,time.perf_counter()+.065),sipp=True)
        if p is not None:
            routes[i]=p;used_groups.clear();local_witness.clear();events.append(dict(target=i,method='direct',success=True,before=len(routes)-1,after=len(routes)))
            continue
        # Gradually expand the causal group, leaving all nonblocking routes
        # fixed. This is not a proof of a minimal conflict core.
        # Exact external collision witnesses exposed by the previous JOINT
        # failure. They may differ from one missing robot's initial votes.
        witnesses=local_witness.get(i,{})
        combined={j:int(v) for j,v in zip(keys,votes)}
        scale=max(1,max(combined.values(),default=0))+1
        for j,v in witnesses.items():
            if j in combined:combined[j]+=int(v)*scale
        ranking=sorted(combined.items(),key=lambda x:(-x[1],x[0]))
        positive=[j for j,v in ranking if v>0]
        k=min(group_cap-1,len(keys),2+(blocked_attempts[i]-1)*2)
        blockers=positive[:k]
        if len(blockers)<k:
            pool=[j for j in keys if j not in blockers]
            if pool:blockers+=rng.choice(pool,size=min(k-len(blockers),len(pool)),replace=False).tolist()
        group=[i]+blockers
        # A failed frozen group is not an excuse for hundreds of redundant
        # retries. Change at least one member if the group was already tried.
        key=(i,tuple(sorted(blockers)))
        if key in used_groups:
            pool=[j for j in positive[:max(2*k,12)] if j not in blockers]
            if not pool:pool=[j for j in keys if j not in blockers]
            if pool and blockers:
                blockers[-1]=int(rng.choice(pool))
            else:break
            group=[i]+blockers;key=(i,tuple(sorted(blockers)))
            if key in used_groups:continue
        used_groups.add(key)
        fixed={j:r for j,r in routes.items() if j not in group}
        remaining=cutoff-time.perf_counter()
        if remaining<=.03:break
        t=time.perf_counter()
        new,stats=local_plan(graph,group,n,fixed,cfg,stride,slot,cap,seed+attempts,min(.38,remaining),branches,variant)
        event=dict(target=i,method='joint',group=group,selected_positive_blockers=len([j for j in blockers if j in positive]),native_failure=int(code),
                   before=len(routes),elapsed=time.perf_counter()-t,stats=stats,success=new is not None)
        if new is not None:
            routes={**fixed,**new};joint_gains+=1;used_groups.clear();local_witness.clear()
        else:local_witness[i]=stats.get('external_witness_votes',{})
        event['after']=len(routes);events.append(event)
        if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(routes),warm_count=warm_count,joint_gains=joint_gains,attempts=attempts)))
    result=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v46_local_joint',graph_kind=graph_kind,cap_ticks=cap,
                warm_count=warm_count,warm_s=warm_s,max_agents_planned=len(routes),local_attempts=attempts,joint_gains=joint_gains,events=events,
                warm_stats={k:v for k,v in warm.items() if k not in ('events','failures')},status='failed',strict_success=False,
                search_s=time.perf_counter()-t0)
    if len(routes)==n:
        p=pad([routes[i].samples for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:fcl,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl=False;result['validation_timeout']=True
        result['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);result.update(cert);result['continuous_certificate_s']=time.perf_counter()-tc
        good=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        result.update(fcl_ok=bool(fcl),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
        if output and good:
            off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
                     primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=stride,reverse=False)
    result['elapsed_s']=time.perf_counter()-t0
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('--slot',type=int,default=9);a.add_argument('--branches',type=int,default=16);a.add_argument('--variant',type=int,default=1);a.add_argument('--graph',default='lanes');a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--warm-fraction',type=float,default=.48);a.add_argument('--group-cap',type=int,default=7)
    p=a.parse_args();print(json.dumps(solve(p.file,p.seed,p.budget,p.slot,p.branches,p.variant,p.graph,p.output,p.absolute_deadline,p.progress,p.warm_fraction,p.group_cap)),flush=True)
