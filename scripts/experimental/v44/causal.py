"""Causal ejection repair on continuous roadmap reservations.
Partial search states are always pairwise feasible for their assigned agents.
A witness trajectory identifies actual conflicts with removed reservations; no
search state is promoted to a full solution before the V43 strict gate.
"""
from solver import *
from roadmap_probe import _load_config
from scipy.sparse.csgraph import connected_components
from collections import deque,Counter
import hashlib

lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int

def precedence_order(graph,s,g,cfg,cuts):
    """Weighted directed dependencies from static cut witnesses and endpoint
    overlap. These are priority hints, not necessary temporal inequalities."""
    n=len(s)
    W=4*(cuts[:n].astype(float)+cuts[n:].T.astype(float))
    # A start close to a different robot's goal should vacate before arrival.
    near=np.linalg.norm(s[:,None,:]-g[None,:,:],axis=-1)<2*cfg.r_agent+1e-9
    np.fill_diagonal(near,False);W+=2*near
    base,score=initial_order(graph,s,g,cfg,'bottleneck')
    priority=np.empty(n);priority[base]=np.linspace(1.,0.,n)
    order=[];alive=np.ones(n,bool)
    while alive.any():
        net=W[:,alive].sum(1)-W[alive,:].sum(0)+priority
        i=int(np.argmax(np.where(alive,net,-np.inf)));order.append(i);alive[i]=False
    _,lab=connected_components(csr_matrix(W>0),directed=True,connection='strong')
    return order,score,W,dict(precedence_edges=int((W>0).sum()),largest_dependency_scc=int(np.bincount(lab).max()),start_cut_edges=int(cuts[:n].sum()),goal_cut_edges=int(cuts[n:].sum()),start_goal_overlap=int(near.sum()))

def exact_conflicts(p,others,cfg,stride):
    diameter=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    a=p.samples
    return [i for i,q in others.items() if lib.route_conflict(a,len(a),q.samples,len(q.samples),diameter,cfg.a_max,cfg.dt,stride)]

def state_key(routes):
    # Avoid identical membership + trajectory schedules under different orderings.
    h=hashlib.blake2b(digest_size=16)
    for i,p in sorted(routes.items()):
        h.update(np.int32(i).tobytes());h.update(p.ids.tobytes());h.update(p.ticks.tobytes())
    return h.digest()

def solve_causal(file,seed,budget,absolute_deadline,output,progress,graph_kind='lanes',mode='causal',guard=0,order_kind='precedence',retime=False,late=False,macro_steps=0,macro_slot=7):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,graph_kind)
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    macro_s=0.;prefix_stats=[];prefix_nodes=np.arange(n,dtype=np.int32)[None,:];prefix_steps=0
    if macro_steps:
        from macro import prefix
        tm=time.perf_counter()
        prefix_nodes,prefix_stats,prefix_steps=prefix(graph,n,stride,macro_slot,min(macro_steps,cap//macro_slot),cfg,seed,min(.8,max(.05,deadline-tm-1.1)))
        macro_s=time.perf_counter()-tm
    prefix_ticks=(len(prefix_nodes)-1)*macro_slot
    cap-=prefix_ticks
    actual_s=graph[0][prefix_nodes[-1]]
    rng=np.random.default_rng(seed)
    cuts=terminal_cut_load(graph,s,g,cfg.r_agent,details=True) if not macro_steps else np.zeros((2*n,n),bool)
    order,score,W,diag=precedence_order(graph,actual_s,g,cfg,cuts)
    if order_kind!='precedence':order,score=initial_order(graph,actual_s,g,cfg,order_kind,cuts)
    # Forecast latest passage through a cut-critical goal using independent
    # static shortest routes; this is a heuristic release hint, not a hard
    # physical constraint or a guarantee. The main horizon is unchanged.
    release=np.zeros(n,np.int32)
    if late:
        xy,off,nb,du=graph
        dist,pred=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=np.arange(n),return_predecessors=True,directed=False)
        for q in range(n):
            ids=[q+n]
            while ids[-1]!=q:
                j=int(pred[q,ids[-1]])
                if j<0:break
                ids.append(j)
            if ids[-1]!=q:continue
            ids=np.asarray(ids[::-1]);a,b=xy[ids[:-1]],xy[ids[1:]];v=b-a
            delta=g[:,None,:]-a[None];vv=np.sum(v*v,axis=1)
            u=np.clip(np.divide(np.sum(delta*v,axis=2),vv,out=np.zeros((n,len(a))),where=vv>0),0,1)
            hit=np.linalg.norm(delta-u[...,None]*v,axis=2)<2*cfg.r_agent+1e-9
            for j in np.flatnonzero(cuts[n:,q]):
                ix=np.flatnonzero(hit[j])
                if len(ix):release[j]=max(release[j],min(cap-4,int(dist[q,ids[ix[-1]+1]])+8))
    cutoff=deadline-(.90 if n>=80 else .65)
    graph_s=time.perf_counter()-t0
    candidates=0;stats=np.zeros(4,np.int64);fails=[];events=[];reason_hist=Counter();visits=Counter();ejected=Counter()
    routes={};best={};memory={};first_pass=0;witnesses=0;actual_ejected=0;unnecessary_removed=0;retime_trials=0;retime_accept=0
    def one(i,fixed,limit=.14,ghost=False):
        nonlocal candidates
        keys=list(fixed);ghosts=actual_s[[j for j in range(n) if j not in fixed and j!=i]] if ghost and guard else None
        p,st,code,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),ghosts,guard if ghost else 0,int(release[i]) if ghost and late else 0,True,start_override=prefix_nodes[-1,i])
        stats[:]+=st[:4];candidates+=1
        v={j:int(x) for j,x in zip(keys,votes[:len(keys)]) if x>0}
        if p is None:reason_hist[int(st[4])]+=1
        return p,v,code,int(st[4])
    def save():
        nonlocal best
        if len(routes)>len(best):
            best=routes.copy()
            if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),candidate_plans=candidates,elapsed_s=time.perf_counter()-t0)))
    # Phase 1: never repeatedly repair a single failed robot before trying
    # others. Budget the per-agent attempt to leave time for late repairs.
    for i in order:
        if time.perf_counter()>=cutoff-.015:break
        p,v,code,reason=one(i,routes,.10,True);first_pass+=1
        if p is not None:routes[i]=p;save()
        else:memory[i]=v;fails.append((i,int(code),len(routes),reason))
    initial_planned=len(routes);init_s=time.perf_counter()-t0-graph_s
    tabu=deque(maxlen=64);tabu.append(state_key(routes));rounds=0;accepts=0;no_improve=0
    while len(routes)<n and time.perf_counter()<cutoff-.030:
        missing=[i for i in order if i not in routes];rounds+=1
        # Prioritise overlooked robots, breaking ties by original criticality.
        i=min(missing,key=lambda j:(visits[j],order.index(j)));visits[i]+=1
        p,v,code,reason=one(i,routes,.065)
        if p is not None:routes[i]=p;save();continue
        fails.append((i,int(code),len(routes),reason))
        memory[i]=v
        if mode=='greedy':break
        keys=list(routes)
        if not keys:break
        # A stable ranking combines low-level blocker evidence, exact endpoint
        # cut witnesses and precedence. Votes alone can overcount failed edges.
        vmax=max(v.values(),default=1)
        rank={j:math.log1p(v.get(j,0))+4*float(cuts[n+j,i])+1.5*float(W[i,j]>0)+.15*ejected[j] for j in keys}
        # A cheap, exact suffix-retiming repair before expensive spatial
        # ejection. Preserve all earlier primitives, delay only at an existing
        # rest point; validate every altered pair before making a trial.
        if retime and mode=='causal':
            repaired=False;started=time.perf_counter()
            ranked=sorted(keys,key=lambda j:(-rank[j],j))
            for j in ranked[:2]:
                r=routes[j];others={a:q for a,q in routes.items() if a!=j}
                # Prefer rest points outside the terminal disk and at least
                # 0.9m from the final goal; do not shift the initial position
                # when other robots need the start region.
                ix=[k for k in range(len(r.ids)-2,0,-1) if np.linalg.norm(graph[0][r.ids[k]]-g[j])>.9][:3]
                for k in ix:
                    for delay in (8,16,32):
                        if time.perf_counter()>min(cutoff-.02,started+.13):break
                        if r.ticks[-1]+delay>cap:continue
                        ids=np.insert(r.ids,k+1,r.ids[k]).astype(np.int32)
                        ticks=np.insert(r.ticks,k+1,r.ticks[k]+delay).astype(np.int32);ticks[k+2:]+=delay
                        candidate=Route(ids,ticks,expand(graph[0],ids,ticks,stride,cfg));retime_trials+=1
                        if exact_conflicts(candidate,others,cfg,stride):continue
                        trial=others.copy();trial[j]=candidate
                        q,_,_,_=one(i,trial,.045)
                        if q is not None:
                            trial[i]=q;routes=trial;save();retime_accept+=1;repaired=True
                            events.append(dict(agent=i,retimed=j,wait_node=int(r.ids[k]),delay_bins=delay,after=len(routes),accepted=True))
                            break
                    if repaired or time.perf_counter()>started+.13:break
                if repaired or time.perf_counter()>started+.13:break
            if repaired:continue
        if mode=='random':
            selected=rng.choice(keys,size=min(len(keys),2+visits[i]%5),replace=False).tolist()
        else:
            ordered=sorted(keys,key=lambda j:(-rank[j],j))
            # Focus on causal blockers first; successive attempts expand the
            # relaxation (not map/radius/horizon) and perturb ties.
            k=min(len(keys),1+min(8,visits[i]//2+no_improve//7))
            selected=ordered[:k]
            if visits[i]%3==0 and len(ordered)>k:
                selected[-1]=ordered[int(rng.integers(k,min(len(ordered),k+6)))]
        fixed={j:q for j,q in routes.items() if j not in selected}
        witness=None;rem=list(selected)
        for expansion in range(3):
            if time.perf_counter()>=cutoff-.025:break
            witness,wv,_,_=one(i,fixed,.09)
            if witness is not None:break
            if not fixed:break
            # Conflict-directed backjump: let the newly exposed blocker set
            # guide the next relaxation, rather than merely doubling radius.
            ranked=sorted(fixed,key=lambda j:(-math.log1p(wv.get(j,0))-4*float(cuts[n+j,i])-1.5*float(W[i,j]>0),j))
            add=ranked[:min(len(ranked),2+expansion)]
            if mode=='random':add=rng.choice(list(fixed),size=len(add),replace=False).tolist()
            for j in add:rem.append(j);del fixed[j]
        if witness is None:
            no_improve+=1;events.append(dict(agent=i,removed=rem,witness=False,before=len(routes),after=len(routes)));continue
        witnesses+=1
        # Only reservations that actually conflict with the witness are ejected.
        # Those relaxed solely to obtain it are restored without replanning.
        relaxed={j:routes[j] for j in rem}
        actual=exact_conflicts(witness,relaxed,cfg,stride)
        if mode=='random':actual=rem
        unnecessary_removed+=len(rem)-len(actual);actual_ejected+=len(actual)
        trial={j:q for j,q in routes.items() if j not in actual};trial[i]=witness
        displaced=sorted(actual,key=lambda j:(-W[j,i],-score[j],j))
        # Reinsert with the witness reserved, naturally delaying permanent goal
        # occupation until the witness has traversed it. Then bounded, exact
        # ejection chain can move other blockers, never evict the witness.
        chain=[];protected={i}
        for j in displaced:
            if time.perf_counter()>=cutoff-.025:break
            q,jv,_,_=one(j,trial,.075)
            if q is not None:trial[j]=q;protected.add(j);continue
            if mode!='causal':continue
            # Exchange a blocked robot for at most one other, selected by the
            # actual conflict witness; do not erode the partial incumbent.
            eligible=[a for a in trial if a not in protected]
            if not eligible:continue
            a=max(eligible,key=lambda a:(jv.get(a,0),cuts[n+a,j],-ejected[a]))
            if jv.get(a,0)==0 and not cuts[n+a,j]:continue
            sub={b:z for b,z in trial.items() if b!=a}
            q,_,_,_=one(j,sub,.065)
            if q is None:continue
            hit=exact_conflicts(q,{a:trial[a]},cfg,stride)
            if hit:del trial[a];chain.append(a)
            trial[j]=q;protected.add(j)
        sig=state_key(trial)
        accept=(len(trial)>len(routes) or (len(trial)==len(routes) and sig not in tabu))
        events.append(dict(agent=i,relaxed=rem,actual=actual,chain=chain,witness=True,before=len(routes),after=len(trial),accepted=accept))
        if accept:
            old=len(routes)
            for j in routes.keys()-trial.keys():ejected[j]+=1
            routes=trial;tabu.append(sig);accepts+=1;save()
            no_improve=0 if len(routes)>old else no_improve+1
        else:no_improve+=1
    result=dict(instance=file.stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,graph_kind=graph_kind,order_kind=order_kind,guard_bins=guard,retime=retime,late_goal=late,release_nonzero=int((release>0).sum()),retime_trials=retime_trials,retime_accepts=retime_accept,
                macro_s=macro_s,macro_prefix_steps=prefix_steps,macro_slot=macro_slot,macro_prefix_ticks=prefix_ticks,macro_stats=prefix_stats,macro_at_goal=int(np.sum(prefix_nodes[-1]==np.arange(n)+n)),graph_s=graph_s,initial_search_s=init_s,search_s=time.perf_counter()-t0-graph_s,roadmap_nodes=len(graph[0]),roadmap_edges=len(graph[2])//2,**diag,first_pass_attempts=first_pass,initial_planned=initial_planned,max_agents_planned=len(best),candidate_plans=candidates,repair_rounds=rounds,accepted_repairs=accepts,witnesses=witnesses,actual_ejected=actual_ejected,unnecessary_ejections_avoided=unnecessary_removed,stats=stats.tolist(),failures=fails,reason_hist=dict(reason_hist),events=events,status='failed',strict_success=False)
    if len(best)==n:
        if prefix_ticks:
            for i in range(n):
                q=best[i];ids=np.r_[prefix_nodes[:-1,i],q.ids].astype(np.int32)
                ticks=np.r_[np.arange(len(prefix_nodes)-1)*macro_slot,q.ticks+prefix_ticks].astype(np.int32)
                best[i]=Route(ids,ticks,expand(graph[0],ids,ticks,stride,cfg))
        p=pad([best[i].samples for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:fcl_ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl_ok=False;result['validation_timeout']=True
        result['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);result.update(cert);result['continuous_certificate_s']=time.perf_counter()-tc
        good=bool(fcl_ok and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        result.update(fcl_ok=bool(fcl_ok),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
        if output and good:
            off=np.r_[0,np.cumsum([len(best[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,primitive_nodes=np.concatenate([best[i].ids for i in range(n)]),primitive_ticks=np.concatenate([best[i].ticks for i in range(n)]),stride=stride,reverse=False)
    result['elapsed_s']=time.perf_counter()-t0
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=pathlib.Path);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--budget',type=float,default=5.);ap.add_argument('--absolute-deadline',type=float);ap.add_argument('--output');ap.add_argument('--progress');ap.add_argument('--graph',choices=['standard','lanes','lane_long'],default='lanes');ap.add_argument('--mode',choices=['causal','random','greedy'],default='causal');ap.add_argument('--guard',type=int,default=0);ap.add_argument('--order',choices=['precedence','cut','bottleneck','flow','distance'],default='precedence')
    ap.add_argument('--macro-steps',type=int,default=0);ap.add_argument('--macro-slot',type=int,default=7);ap.add_argument('--retime',action='store_true');ap.add_argument('--late',action='store_true');a=ap.parse_args();print(json.dumps(solve_causal(a.file,a.seed,a.budget,a.absolute_deadline,a.output,a.progress,a.graph,a.mode,a.guard,a.order,a.retime,a.late,a.macro_steps,a.macro_slot)),flush=True)
