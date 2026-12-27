"""V51: hard-query / soft-proposal / exact-witness transactional repair.
The partial state contains only pair-compatible committed routes; a soft path
is never committed until every incompatible reservation has been removed.
No completeness or minimal-ejection claim. Old versions unchanged.
"""
from __future__ import annotations
import sys,pathlib,time,ctypes,math,argparse,json
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
from light_support import (Route, Pool, native_plan, enhanced_build, express_graph,
    reverse_graph, ReverseReservationCache, initial_order, terminal_cut_load,
    load_instance, environment_from_instance, CRPRConfig, _load_config, expand, validate_save)
from roadmap_probe import fp,ip,lp
soft=ctypes.CDLL(str(HERE/'soft_kernel.so'))
Ptr=ctypes.POINTER(ctypes.c_double)
soft.soft_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.POINTER(Ptr),ctypes.c_int,ip,fp,ctypes.c_int,ctypes.c_double,ip,ip,lp]
soft.soft_plan.restype=ctypes.c_int

def soft_proposal(graph,i,n,cap,stride,routes,cfg,deadline,weights,penalty=12.):
    paths=[r.samples for r in routes.values()]
    arr=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
    lens=np.array([len(p) for p in paths],np.int32)
    ids=np.zeros(cap+1,np.int32);ticks=ids.copy();st=np.zeros(2,np.int64)
    ms=int((deadline-time.perf_counter())*1000)
    if ms<1:return None,-2,st
    rc=soft.soft_plan(graph[0],len(graph[0]),*graph[1:],i,i+n,cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,arr,len(paths),lens,np.ascontiguousarray(weights,dtype=np.float64),ms,penalty,ids,ticks,st)
    if rc<=0:return None,int(rc),st
    ids=ids[:rc].copy();ticks=ticks[:rc].copy()
    return Route(ids,ticks,expand(graph[0],ids,ticks,stride,cfg)),int(rc),st

def actual_blockers(candidate,routes,pair):
    return [j for j,p in routes.items() if pair.conflict(candidate,p)]

def route_key(q):
    return (q.ids.tobytes(),q.ticks.tobytes())

def state_key(routes):
    return tuple((j,route_key(p)) for j,p in sorted(routes.items()))

def initialize(file,kind):
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph=express_graph(env,s,g,cfg,bs)[0] if kind=='express' else enhanced_build(env,s,g,cfg,bs,.75,'lanes' if kind in ('staggered','center_long') else kind)
    if kind in ('staggered','center_long'):
        from gate_throughput import add_tracks
        graph=add_tracks(graph,env,cfg,stride,kind=='staggered')
    cut=terminal_cut_load(graph,s,g,cfg.r_agent,details=True);order,score=initial_order(graph,s,g,cfg,'cut',cut)
    return d,cfg,graph,cap,stride,cut,order,score

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode='witness',graph_kind='lanes',phase=.65):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,graph,cap,stride,cut,order,score=initialize(file,graph_kind);n=len(order)
    rgraph,perm=reverse_graph(graph,n);reverse=ReverseReservationCache(graph,rgraph,perm,cap,stride,cfg)
    cutoff=deadline-(1.05 if n>=80 else .68);cover=t0+(cutoff-t0)*phase
    pair=Pool(n,cfg,stride);rng=np.random.default_rng(seed);routes={};best={};hard_calls=0;soft_calls=0
    difficulty=np.ones(n);attempts=np.zeros(n,int);seen=set();log=[];events=[];last_info={};best_s=0.
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,graph_kind=graph_kind,graph_s=time.perf_counter()-t0,strict_success=False,status='failed',cap_ticks=cap,events=events,hard_log=log)
    def hard(i,fixed,until,limit=.10,backwards=None):
        nonlocal hard_calls
        if backwards is None:backwards=hard_calls%4==3
        t=time.perf_counter();lim=min(until,t+limit)
        before=reverse.build_s
        if backwards:p,st,rc,v=reverse.plan(i,n,fixed,lim)
        else:p,st,rc,v=native_plan(graph,i,n,cap,stride,fixed,cfg,lim,sipp=True)
        hard_calls+=1
        log.append(dict(agent=int(i),fixed=len(fixed),reverse=bool(backwards),rc=int(rc),reason=int(st[4]),expanded=int(st[0]),tests=int(st[1]),elapsed_s=time.perf_counter()-t,reverse_build_s=reverse.build_s-before))
        return p,int(rc),np.asarray(v)
    def remember():
        nonlocal best,best_s
        if len(routes)>len(best):
            best=routes.copy();best_s=time.perf_counter()-t0
            if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),hard_calls=hard_calls,soft_calls=soft_calls)))
    for k,i in enumerate(order):
        if time.perf_counter()>=cover-.015:break
        p,rc,v=hard(i,routes,cover,min(.14,max(.002,(cover-time.perf_counter())/(n-k))))
        if p is not None:routes[i]=p
        else:last_info[i]=(rc,len(routes));difficulty[i]+=1.
    r['initial_attempted']=len(log);r['initial_planned']=len(routes);remember()
    repair_attempt=0;seen.add(state_key(routes))
    while len(best)<n and time.perf_counter()<cutoff-.035:
        missing=[i for i in order if i not in routes]
        if not missing:remember();break
        # Fair cycling, with hard-to-insert memory affecting proposal costs.
        i=min(missing,key=lambda a:(attempts[a],-difficulty[a],-score[a],a));attempts[i]+=1
        p,rc,v=hard(i,routes,cutoff-.015,min(.10,max(.01,(cutoff-time.perf_counter())*.25)))
        if p is not None:routes[i]=p;remember();continue
        difficulty[i]=min(20.,difficulty[i]+1.);repair_attempt+=1
        keys=list(routes)
        if not keys or time.perf_counter()>=cutoff-.04:continue
        rank=np.array(v,float);critical=np.array([cut[n+a,i] for a in keys]);rank+=critical*(rank.max(initial=0)+1)
        k=min(len(keys),2+(attempts[i]-1)%6)
        ranked=np.argsort(-rank,kind='stable')[:min(len(keys),2*k)]
        chosen=rng.choice(ranked,k,replace=False);chosen[0]=int(np.argmax(rank));rem=[keys[x] for x in np.unique(chosen)]
        witness=None;soft_rc=None;soft_st=None;soft_s=0.;method='vote';probe_log=[]
        if mode=='release':
            # Correction-set refinement, not an IIS: start with relaxing a
            # group and restore constraints while retaining a witness path.
            # All probes use one direction and snapshot; UNKNOWN isn't UNSAT.
            t=time.perf_counter();until=min(cutoff-.035,t+.20)
            backwards=log[-1]['reverse']
            # Try the opposite direction on the intact snapshot first.
            q,rr,_=hard(i,routes,until,.035,not backwards)
            probe_log.append(dict(released=[],rc=rr,direction=not backwards))
            if q is not None:
                witness=q;rem=actual_blockers(q,routes,pair)
            else:
                ranking=[keys[x] for x in np.argsort(-rank,kind='stable')]
                # Start with small high-ranked group, then larger partitions.
                groups=[ranking[:k],ranking[:max(k,len(keys)//2)],ranking[max(k,len(keys)//2):],ranking]
                for group in groups:
                    if not group or time.perf_counter()>=until-.008:break
                    q,rr,_=hard(i,{a:z for a,z in routes.items() if a not in group},until,.04,backwards)
                    probe_log.append(dict(released=[int(a) for a in group],rc=rr,direction=backwards))
                    if q is not None:
                        bs=actual_blockers(q,routes,pair)
                        if witness is None or len(bs)<len(rem):witness=q;rem=bs
                        if len(rem)<=1:break
                # Only restore groups from a known feasible release set.
                while witness is not None and len(rem)>1 and time.perf_counter()<until-.008:
                    improved=False
                    for group in (rem[:len(rem)//2],rem[len(rem)//2:]):
                        if time.perf_counter()>=until-.008:break
                        q,rr,_=hard(i,{a:z for a,z in routes.items() if a not in group},until,.035,backwards)
                        probe_log.append(dict(released=[int(a) for a in group],rc=rr,direction=backwards))
                        if q is not None:
                            bs=actual_blockers(q,routes,pair)
                            if len(bs)<len(rem):
                                witness=q;rem=bs;improved=True;break
                    if not improved:break
            soft_s=time.perf_counter()-t
            if witness is not None and len(rem)<=max(4,k+2):method='release'
            else:witness=None
            if witness is None:rem=[keys[x] for x in np.unique(chosen)]
        elif mode!='vote':
            # Soft search uses distinct reservation owners, not collision
            # frequency. Difficulty makes repeatedly evicted owners costly.
            t=time.perf_counter();soft_calls+=1
            weights=[1. if mode=='witness_uniform' else 1.+.25*difficulty[a] for a in keys]
            witness,soft_rc,soft_st=soft_proposal(graph,i,n,cap,stride,routes,cfg,min(cutoff-.025,t+.07),weights)
            soft_s=time.perf_counter()-t
            if witness is not None:
                actual=actual_blockers(witness,routes,pair)
                # Large witness sets risk spending all remaining time
                # reinserting. Use existing hard repair as explicit fallback.
                if len(actual)<=min(len(keys),max(4,k+2)):
                    rem=actual
                else:witness=None
        if mode!='release':method='witness' if witness is not None else 'vote'
        trial={a:p for a,p in routes.items() if a not in rem}
        seq=[i]+sorted(rem,key=lambda a:(-difficulty[a],-score[a],a))
        if witness is not None:
            trial[i]=witness;seq=seq[1:]
        for j in seq:
            if time.perf_counter()>=cutoff-.015:break
            z,_,_=hard(j,trial,cutoff-.015,.09)
            if z is not None:trial[j]=z
        # Transaction: keep pair-compatible state; allow equal-size exchanges
        # but avoid exact revisits. Cardinality remains first objective.
        novel=state_key(trial) not in seen
        before=len(routes);after=len(trial)
        delta=float(sum(difficulty[a] for a in trial if a not in routes)-sum(difficulty[a] for a in routes if a not in trial))
        accept=bool(after>before or (after==before and i in trial and novel and (mode not in ('witness','release') or delta>=-1e-9)))
        events.append(dict(agent=int(i),hard_rc=rc,method=method,removed=[int(a) for a in rem],before=before,after=after,accepted=accept,novel=novel,difficulty_delta=delta,soft_rc=soft_rc,soft_s=soft_s,soft_stats=soft_st.tolist() if soft_st is not None else None,probes=probe_log,original_vote_top=[int(keys[x]) for x in ranked[:k]]))
        if accept:
            routes=trial;seen.add(state_key(routes));remember()
    r.update(max_agents_planned=len(best),hard_calls=hard_calls,soft_calls=soft_calls,repair_attempts=repair_attempt,best_s=best_s,reverse_cache=dict(hits=reverse.hits,misses=reverse.misses,build_s=reverse.build_s))
    if len(best)==n:
        r['solution_ticks']=max(int(q.ticks[-1]) for q in best.values())
        if r['solution_ticks']<=cap:validate_save(best,graph,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['vote','witness','witness_uniform','release'],default='witness');a.add_argument('--graph',choices=['lanes','lane_long','express','staggered','center_long'],default='lanes');a.add_argument('--phase',type=float,default=.65);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.graph,x.phase)),flush=True)
