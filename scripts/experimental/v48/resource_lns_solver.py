"""Gate transit, delayed terminal admission, and optional direction-event scheduling.
A repair searches event schedules by replacing a bounded set of routes. No
global completeness claim. Original map, dynamics, horizon and 5 s budget.
"""
from __future__ import annotations
import pathlib,sys,ctypes,math,time,json,argparse,os
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
from resources import graph_with_transit, windows, terminal_roles
from express import express_graph
from cut_deadlines import preprocess,combine
from cut_certificate import certificate
sys.path.insert(0,str(HERE.parent/'v47'))
from event_solver import validate_save
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import (Route,expand,initial_order,terminal_cut_load,CRPRConfig,_load_config,load_instance,environment_from_instance)
from roadmap_probe import fp,ip,lp,lib
native=ctypes.CDLL(str(HERE/'cut_kernel.so'))
native.cut_plan.argtypes=lib.roadmap_plan.argtypes+[ip,ip,ip,ip]
native.cut_plan.restype=ctypes.c_int

def plan(graph,i,n,cap,stride,routes,cfg,deadline,lo,hi,release=0,ghosts=None,guard=0,rev=None,cn=None):
    ids=np.zeros(cap+1,np.int32);ts=ids.copy();stats=np.zeros(5,np.int64)
    paths=[r.samples for r in routes.values()]
    ex=[2**31-1]*len(paths)
    if ghosts is not None and guard:
        paths.extend(np.ascontiguousarray(p[None,:]) for p in ghosts);ex.extend([guard*stride]*len(ghosts))
    Ptr=ctypes.POINTER(ctypes.c_double)
    res=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
    lengths=np.array([len(p) for p in paths],np.int32);expires=np.array(ex,np.int32);votes=np.zeros(len(paths),np.int32);z=np.zeros(1,np.int32)
    hi,owner=combine(hi,routes,cn)
    budget=max(0,int((deadline-time.perf_counter())*1000))
    if budget<=0:return None,stats,-2,votes
    rc=native.cut_plan(graph[0],len(graph[0]),*graph[1:],i,n+i,cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,res,len(paths),lengths,budget,
                             ids,ts,stats,votes,expires,int(release),1,z,z,z,0,lo,hi,rev,owner)
    if rc<=0:return None,stats,rc,votes
    ids=ids[:rc].copy();ts=ts[:rc].copy()
    return Route(ids,ts,expand(graph[0],ids,ts,stride,cfg)),stats,rc,votes

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode='release',phase_sign=None,guard=0):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph,gates,macro_count=express_graph(env,s,g,cfg,bs)
    starts,goals,cross,traffic=terminal_roles(s,g,gates,cfg.r_agent)
    cut=terminal_cut_load(graph,s,g,cfg.r_agent,details=True)
    cut_goals=cut[n:].sum(1);cut_starts=cut[:n].sum(1)
    rng=np.random.default_rng(seed);release=np.zeros(n,int)
    if mode in ('release','phase','nomacro','adaptive'):
        # Gate occupation postponed until near the end. This constrains
        # only a small structurally identified subset, not every goal.
        release[goals>0]=max(0,cap-round(2.5/bs))
    phase=None
    if mode=='phase':
        sign=phase_sign if phase_sign is not None else (1 if seed%2==0 else -1)
        # A same-direction sweep with staggered switch time across walls.
        # Early/late phases allow both directions while respecting ordering.
        phase=[(sign,int(np.clip(cap*.50+sign*(j-(len(gates)-1)/2)*3.0/bs,cap*.35,cap*.65))) for j in range(len(gates))]
    lo,hi=windows(graph,gates,cfg,cap,phase)
    rev,cn=preprocess(graph,cfg,file)
    # Crossers/departing throat occupants are prioritized; permanent throat
    # goals are placed late. When a start is in a throat, departure wins.
    init,base=initial_order(graph,s,g,cfg,'cut',cut)
    if mode=='macro':
        score=base
    else:
        score=base+3.5*cross+6*starts-6*goals
        if mode=='phase':
            direction=np.sign(g[:,0]-s[:,0]);score+=2*(direction==sign)*cross
    order=sorted(range(n),key=lambda i:(-score[i],-np.linalg.norm(s[i]-g[i]),i))
    if mode=='macro':order=init
    clock=time.perf_counter()
    result=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],mode=mode,seed=seed,strict_success=False,status='failed',cap_ticks=cap,
        graph_nodes=len(graph[0]),graph_edges=len(graph[2]),macro_candidate_count=macro_count,gates=traffic,phase=phase,late_goals=np.flatnonzero(release).tolist(),
        graph_s=clock-t0,events=[],failures=[],certified_goal_blockers=list(cn))
    cutoff=deadline-(1.05 if n>=80 else .68)
    routes={};best={};stats=np.zeros(5,np.int64);attempts=repairs=accepted=plans=0;stall=0;mem={};failure_count=np.zeros(n,int)
    cert=certificate(file)['certificates']
    resource_owners={i:{x['robot'] for x in cert if x['kind']=='goal' and i in x['agents']} for i in range(n)}
    # Priority first visits every agent once, without repairing an early
    # failed request repeatedly while much of population is still unseen.
    score=base+2.5*cross+6*starts-7*np.array([i in cn for i in range(n)])
    order=sorted(range(n),key=lambda i:(-score[i],-np.linalg.norm(s[i]-g[i]),i))
    def one(i,fixed,limit=.085):
        nonlocal plans,stats
        keys=list(fixed)
        p,st,rc,votes=plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),lo,hi,release[i],None,0,rev,cn)
        plans+=1;stats+=st;return p,rc,keys,votes[:len(keys)],int(st[4])
    def record():
        nonlocal best,stall
        if len(routes)>len(best):
            best=routes.copy();stall=0
            if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),attempts=attempts,elapsed_s=time.perf_counter()-t0)))
    for i in order:
        if time.perf_counter()>=min(cutoff-.02,t0+(cutoff-t0)*.58):break
        attempts+=1;p,rc,keys,votes,reason=one(i,routes)
        if p is not None:routes[i]=p
        else:
            mem[i]={a:int(v) for a,v in zip(keys,votes) if v>0};failure_count[i]+=1
            result['failures'].append([i,int(rc),len(routes),reason])
        record()
    result['first_pass_agents']=len(routes);result['first_pass_attempts']=attempts
    downhill=0;restarts=0
    while len(best)<n and time.perf_counter()<cutoff-.02:
        missing=[i for i in order if i not in routes]
        if not missing:record();break
        # Fair service among missing requests, prioritize structural
        # demands rather than one repeatedly failing agent.
        missing.sort(key=lambda i:(failure_count[i],-score[i]))
        i=missing[0];attempts+=1;p,rc,keys,votes,reason=one(i,routes)
        if p is not None:routes[i]=p;record();continue
        failure_count[i]+=1;stall+=1;repairs+=1
        result['failures'].append([i,int(rc),len(routes),reason]);mem[i]={a:int(v) for a,v in zip(keys,votes) if v>0}
        if not keys:continue
        miss=[i]
        # Enlarge repair to a gate-related bundle only on measured plateau.
        if stall>=5:
            common=[j for j in missing[1:] if resource_owners[j]&resource_owners[i]]
            miss+=common[:min(3,stall//5)]
        owners=set().union(*(resource_owners[j] for j in miss))&set(keys)
        rank=np.maximum(votes,np.array([sum(mem.get(b,{}).get(a,0) for b in miss) for a in keys])).astype(float)
        rank+=np.array([a in owners for a in keys])*(rank.max(initial=0)+1)*2
        k=min(len(keys),3+min(stall//3,12)+len(miss)-1)
        selected=list(sorted(owners,key=lambda a:-score[a]))[:k]
        top=[keys[j] for j in np.argsort(-rank,kind='stable') if keys[j] not in selected][:max(k-len(selected),2*(k-len(selected)))]
        if top and len(selected)<k:selected+=list(map(int,rng.choice(top,min(k-len(selected),len(top)),replace=False)))
        trial={a:p for a,p in routes.items() if a not in selected}
        seq=miss+sorted(selected,key=lambda a:-score[a])
        if stall>=10 and repairs%3==0:rng.shuffle(seq)
        for j in seq:
            if j in trial:continue
            if time.perf_counter()>=cutoff-.015:break
            q,*_=one(j,trial,.07)
            if q is not None:trial[j]=q
        gain=len(trial)-len(routes)
        # Bounded downhill transitions are search-only; do not erase best.
        # Preserve complete certified candidates as usual.
        lower=stall>=8 and repairs%3==0 and gain>=-3 and i in trial
        accept=(gain>=0 and (i in trial or gain>0)) or lower
        result['events'].append(dict(missing=miss,removed=selected,resource_owners=sorted(owners),before=len(routes),after=len(trial),accepted=accept,downhill=bool(lower and gain<0)))
        if accept:
            routes=trial;accepted+=1;downhill+=int(gain<0);record()
        if len(routes)<len(best)-6 or (stall>=18 and repairs%7==0):
            routes=best.copy();restarts+=1;stall=max(3,stall//2)
    result['downhill_accepts']=downhill;result['archive_restarts']=restarts
    result.update(max_agents_planned=len(best),attempts=attempts,repairs=repairs,subset_accepts=accepted,candidate_plans=plans,stats=stats.tolist())
    if len(best)==n:
        result['solution_ticks']=max(int(q.ticks[-1]) for q in best.values())
        if result['solution_ticks']<=cap:validate_save(best,graph,d,cfg,stride,deadline,output,result)
    result['elapsed_s']=time.perf_counter()-t0
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['macro','release','phase','nomacro','adaptive'],default='release');a.add_argument('--phase-sign',type=int,choices=[-1,1]);a.add_argument('--guard',type=int,default=0);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.phase_sign,x.guard)),flush=True)
