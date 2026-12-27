"""Gate transit, delayed terminal admission, and optional direction-event scheduling.
A repair searches event schedules by replacing a bounded set of routes. No
global completeness claim. Original map, dynamics, horizon and 5 s budget.
"""
from __future__ import annotations
import pathlib,sys,ctypes,math,time,json,argparse,os
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
from resources import graph_with_transit, windows, terminal_roles
from joint_parking import joint_parking_targets as parking_targets
sys.path.insert(0,str(HERE.parent/'v47'))
from event_solver import validate_save
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import (Route,expand,initial_order,terminal_cut_load,CRPRConfig,_load_config,load_instance,environment_from_instance)
from roadmap_probe import fp,ip,lp,lib
native=ctypes.CDLL(str(HERE/'parking_kernel.so'))
native.parking_plan.argtypes=lib.roadmap_plan.argtypes+[ip,ip,ctypes.c_int]
native.parking_plan.restype=ctypes.c_int

def plan(graph,i,n,cap,stride,routes,cfg,deadline,lo,hi,release=0,ghosts=None,guard=0,start=None,goal=None,start_tick=0):
    ids=np.zeros(cap+1,np.int32);ts=ids.copy();stats=np.zeros(5,np.int64)
    paths=[r.samples for r in routes.values()]
    ex=[2**31-1]*len(paths)
    if ghosts is not None and guard:
        paths.extend(np.ascontiguousarray(p[None,:]) for p in ghosts);ex.extend([guard*stride]*len(ghosts))
    Ptr=ctypes.POINTER(ctypes.c_double)
    res=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
    lengths=np.array([len(p) for p in paths],np.int32);expires=np.array(ex,np.int32);votes=np.zeros(len(paths),np.int32);z=np.zeros(1,np.int32)
    budget=max(0,int((deadline-time.perf_counter())*1000))
    if budget<=0:return None,stats,-2,votes
    rc=native.parking_plan(graph[0],len(graph[0]),*graph[1:],i if start is None else int(start),n+i if goal is None else int(goal),cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,res,len(paths),lengths,budget,
                             ids,ts,stats,votes,expires,int(release),1,z,z,z,0,lo,hi,int(start_tick))
    if rc<=0:return None,stats,rc,votes
    ids=ids[:rc].copy();ts=ts[:rc].copy()
    return Route(ids,ts,expand(graph[0],ids,ts,stride,cfg)),stats,rc,votes

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode='joint_parking',phase_sign=None,guard=0):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph,gates,macro_count=graph_with_transit(env,s,g,cfg,bs,mode!='nomacro')
    starts,goals,cross,traffic=terminal_roles(s,g,gates,cfg.r_agent)
    cut=terminal_cut_load(graph,s,g,cfg.r_agent,details=True)
    cut_goals=cut[n:].sum(1);cut_starts=cut[:n].sum(1)
    targets,berths=parking_targets(graph,s,g,gates,cfg,cut,seed)
    parked=np.flatnonzero(targets!=np.arange(n)+n)
    rng=np.random.default_rng(seed);release=np.zeros(n,int)
    if mode in ('release','phase','nomacro','adaptive','joint_parking'):
        # Gate occupation postponed until near the end. This constrains
        # only a small structurally identified subset, not every goal.
        release[(goals>0)&(targets==np.arange(n)+n)]=max(0,cap-round(2.5/bs))
    phase=None
    if mode=='phase':
        sign=phase_sign if phase_sign is not None else (1 if seed%2==0 else -1)
        # A same-direction sweep with staggered switch time across walls.
        # Early/late phases allow both directions while respecting ordering.
        phase=[(sign,int(np.clip(cap*.50+sign*(j-(len(gates)-1)/2)*3.0/bs,cap*.35,cap*.65))) for j in range(len(gates))]
    lo,hi=windows(graph,gates,cfg,cap,phase)
    # Crossers/departing throat occupants are prioritized; permanent throat
    # goals are placed late. When a start is in a throat, departure wins.
    init,base=initial_order(graph,s,g,cfg,'cut',cut)
    if mode=='macro':
        score=base
    else:
        score=base+2.5*cross+6*starts-6*goals
        score[parked]+=7
        if mode=='phase':
            direction=np.sign(g[:,0]-s[:,0]);score+=2*(direction==sign)*cross
    order=sorted(range(n),key=lambda i:(-score[i],-np.linalg.norm(s[i]-g[i]),i))
    if mode=='macro':order=init
    clock=time.perf_counter()
    result=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],mode=mode,seed=seed,strict_success=False,status='failed',cap_ticks=cap,
        graph_nodes=len(graph[0]),graph_edges=len(graph[2]),macro_candidate_count=macro_count,gates=traffic,phase=phase,late_goals=np.flatnonzero(release).tolist(),
        graph_s=clock-t0,events=[],failures=[],berths=berths)
    final_cutoff=deadline-(1.05 if n>=80 else .68)
    cutoff=final_cutoff-(.30 if len(parked) else 0.)
    routes={};best={};stats=np.zeros(5,np.int64);attempts=repairs=accepted=plans=0;stall=0;mem={};failure_count=np.zeros(n,int)
    def one(i,fixed,limit=.10):
        nonlocal plans,stats
        keys=list(fixed)
        ghost=s[[j for j in range(n) if j not in fixed and j!=i]] if guard else None
        p,st,rc,votes=plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),lo,hi,release[i],ghost,guard,goal=targets[i])
        plans+=1;stats+=st;return p,rc,keys,votes[:len(keys)],int(st[4])
    while order and time.perf_counter()<cutoff-.018:
        i=order.pop(0)
        if i in routes:continue
        attempts+=1
        p,rc,keys,votes,reason=one(i,routes)
        if p is not None:routes[i]=p
        else:
            stall+=1;failure_count[i]+=1
            result['failures'].append([i,int(rc),len(routes),reason])
            mem[i]={a:int(v) for a,v in zip(keys,votes) if v>0}
            if keys and time.perf_counter()<cutoff-.04:
                repairs+=1
                # Event-related conflict repair: use actual collision votes,
                # graph cut evidence, and the pending requests sharing a wall.
                miss=[i]+[a for a in order if a not in routes and a!=i][:min(3,stall//5)]
                critical=np.array([sum(cut[n+a,b] for b in miss) for a in keys])
                aggregate=np.array([sum(mem.get(b,{}).get(a,0) for b in miss) for a in keys])
                rank=np.maximum(votes,aggregate).astype(float)
                rank+=critical*(rank.max(initial=0)+1)
                k=min(len(keys),2+(stall//3)%7+len(miss)-1)
                top=np.argsort(-rank,kind='stable')[:min(len(keys),max(k,2*k))]
                sel=rng.choice(top,k,replace=False);sel[0]=int(np.argmax(rank));rem=[keys[j] for j in np.unique(sel)]
                trial={a:p for a,p in routes.items() if a not in rem}
                seq=miss+sorted(rem,key=lambda a:-score[a])
                if repairs%5==0:rng.shuffle(seq)
                for j in seq:
                    if j in trial:continue
                    if time.perf_counter()>=cutoff-.015:break
                    pp,*_=one(j,trial,limit=.09)
                    if pp is not None:trial[j]=pp
                accept=len(trial)>=len(routes) and (i in trial or len(trial)>len(routes))
                result['events'].append(dict(missing=miss,removed=rem,before=len(routes),after=len(trial),accepted=accept))
                if accept:
                    accepted+=1;routes=trial
                    order=[j for j in order if j not in routes]
                    for j in rem:
                        if j not in routes and j not in order:order.append(j)
            if i not in routes:order.append(i)
        if len(routes)>len(best):
            best=routes.copy();stall=0
            if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),attempts=attempts,elapsed_s=time.perf_counter()-t0)))
    result.update(max_provisional_agents_planned=len(best),max_agents_planned=int(sum(targets[i]==n+i for i in best)),attempts=attempts,repairs=repairs,subset_accepts=accepted,candidate_plans=plans,stats=stats.tolist(),docking=[])
    if len(best)==n:
        # All provisional assignments are mutually collision-free, with
        # parking goals held. Replacing only a stationary tail preserves
        # the certified prefixes. Try each final docking in both orders.
        pending=list(map(int,parked));pending.sort(key=lambda i:int(best[i].ticks[-1]))
        max_docked=[0];attempted=[0]
        def dock(completed,remaining):
            max_docked[0]=max(max_docked[0],len(pending)-len(remaining))
            if not remaining:return completed
            if time.perf_counter()>=final_cutoff-.012 or attempted[0]>=32:return None
            for i in remaining:
                if time.perf_counter()>=final_cutoff-.01:break
                r=completed[i];fixed={j:q for j,q in completed.items() if j!=i}
                q,st,rc,votes=plan(graph,i,n,cap,stride,fixed,cfg,min(final_cutoff,time.perf_counter()+.07),lo,hi,start=targets[i],goal=n+i,start_tick=int(r.ticks[-1]))
                attempted[0]+=1
                result['docking'].append(dict(agent=i,remaining=len(remaining),rc=int(rc),start_tick=int(r.ticks[-1])))
                if q is None:continue
                ids=np.r_[r.ids,q.ids[1:]].astype(np.int32);ts=np.r_[r.ticks,q.ticks[1:]].astype(np.int32)
                trial=completed.copy();trial[i]=Route(ids,ts,expand(graph[0],ids,ts,stride,cfg))
                z=dock(trial,[j for j in remaining if j!=i])
                if z is not None:return z
            return None
        completed=dock(best,pending)
        result['max_agents_planned']=n-len(pending)+max_docked[0]
        if completed is None:
            result['pending_docking_count']=len(pending)-max_docked[0];result['elapsed_s']=time.perf_counter()-t0;return result
        best=completed
        result['solution_ticks']=max(int(q.ticks[-1]) for q in best.values())
        if result['solution_ticks']<=cap:validate_save(best,graph,d,cfg,stride,deadline,output,result)
    result['elapsed_s']=time.perf_counter()-t0
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['joint_parking'],default='joint_parking');a.add_argument('--phase-sign',type=int,choices=[-1,1]);a.add_argument('--guard',type=int,default=0);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.phase_sign,x.guard)),flush=True)
