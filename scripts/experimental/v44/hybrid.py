"""Full-assignment repair seeded by low-conflict relaxed reservation witnesses.
No Path Relinking. Candidate collisions are allowed during search, never in
accepted final solutions. Dynamic conflict weights are only search guidance.
"""
from causal import *
from roadmap_probe import _load_config
from conflicts import Evaluator,route_score,temporal_move
from collections import Counter
def solve_hybrid(file,seed,budget,absolute_deadline,output,progress,graph_kind='lanes',mode='weighted'):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=stride*cfg.dt;graph=enhanced_build(env,s,g,cfg,bs,.75,graph_kind)
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs);rng=np.random.default_rng(seed)
    cutoff=deadline-(.90 if n>=80 else .65)
    order,score=initial_order(graph,s,g,cfg,'cut' if file.stem.startswith('Narrow') else 'bottleneck')
    graph_s=time.perf_counter()-t0
    ev=Evaluator(cfg,stride);stats=np.zeros(4,np.int64);plans=0;events=[];weights=np.ones((n,n),np.int32);np.fill_diagonal(weights,0)
    # Native counters accumulated without rebinding.
    def one(i,fixed,limit=.09):
        nonlocal plans
        p,st,code,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),sipp=True)
        stats[:]+=st[:4];plans+=1;return p,code,votes
    xy,off,nb,du=graph;dist,pred=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=np.arange(n),return_predecessors=True,directed=False)
    initial={}
    for i in range(n):
        j=i+n;ids=[j]
        if not np.isfinite(dist[i,j]) or dist[i,j]>cap:return dict(instance=file.stem,status='static_failure',strict_success=False)
        while j!=i:
            j=int(pred[i,j]);ids.append(j)
        ids=np.asarray(ids[::-1],np.int32);ticks=np.rint(dist[i,ids]).astype(np.int32);initial[i]=Route(ids,ticks,expand(xy,ids,ticks,stride,cfg))
    routes={};failed={}
    # Try the entire population, but reserve a floor for full assignment repair.
    init_cut=min(cutoff-.45,t0+(cutoff-t0)*.62)
    for i in order:
        if time.perf_counter()>init_cut:break
        p,code,v=one(i,routes,.085)
        if p is not None:routes[i]=p
        else:failed[i]={j:int(k) for j,k in zip(routes,v)}
    priority_planned=len(routes);witness_init=0
    # Missing robots receive a low-conflict route by progressively relaxing
    # blockers of the current reservations. Fall back to static path only
    # when witness generation cannot produce a route in the allocated budget.
    for i in order:
        if i in routes:continue
        p=None
        if time.perf_counter()<cutoff-.26:
            v=failed.get(i,{})
            if not v:
                p,_,vv=one(i,routes,.035);v={j:int(k) for j,k in zip(routes,vv)}
            if p is None:
                ranked=sorted(routes,key=lambda j:-v.get(j,0))
                for k in (3,7):
                    if time.perf_counter()>cutoff-.22:break
                    fixed={j:q for j,q in routes.items() if j not in ranked[:k]}
                    p,_,_=one(i,fixed,.05)
                    if p is not None:break
        if p is not None:witness_init+=1
        routes[i]=p if p is not None else initial[i]
    m=ev.matrix(routes);best=(route_score(routes,m),routes.copy(),m.copy());initial_conflicts=best[0][0]
    init_s=time.perf_counter()-t0-graph_s
    rounds=accepts=stall=0;temporal_accepts=0;last={};max_weight=1;best_progress=initial_conflicts
    def update_progress():
        if progress:pathlib.Path(progress).write_text(json.dumps(dict(best_conflicts=best[0][0],candidate_plans=plans,elapsed_s=time.perf_counter()-t0)))
    update_progress()
    while best[0][0]>0 and time.perf_counter()<cutoff-.025:
        rounds+=1;deg=(m*weights).sum(1);conf=np.flatnonzero(deg)
        if not len(conf):break
        # Breakout min-conflicts: repeatedly violated pairs gain weight, but
        # the true incumbent is always ranked by unweighted collision count.
        if mode=='weighted' and stall and stall%5==0:
            weights=np.minimum(20,weights+m);max_weight=max(max_weight,int(weights.max()))
        choice=sorted(conf,key=lambda i:(-(deg[i]/(1+.3*last.get(int(i),0))),int(i)))
        i=int(choice[rounds%min(3,len(choice))]);last[i]=last.get(i,0)+1
        candidates=[];fixed={j:q for j,q in routes.items() if j!=i}
        p,_,v=one(i,fixed,.07)
        if p is not None:candidates.append(p)
        else:
            # Candidate generation with causal masks of increasing size;
            # all resulting conflicts are measured against the full population.
            keys=list(fixed);votes={j:int(k) for j,k in zip(keys,v)}
            ranked=sorted(keys,key=lambda j:-(math.log1p(votes.get(j,0))+2*m[i,j]*weights[i,j]))
            for k in (2,5,min(10,3+stall//2)):
                if time.perf_counter()>=cutoff-.025:break
                relax={j:q for j,q in fixed.items() if j not in ranked[:k]}
                q,_,_=one(i,relax,.05)
                if q is not None:candidates.append(q)
                if q is not None and len(candidates)>=2:break
        if rounds%3==0 and time.perf_counter()<cutoff-.03:
            z=temporal_move(routes,m,i,ev,graph,cfg,stride,cap,min(cutoff,time.perf_counter()+.04))
            if z:candidates.append(z[1])
        if candidates:
            old=int(m[i]@weights[i]);options=[]
            for q in candidates:
                cnt,row=ev.delta(routes,m,i,q);cost=int(row@weights[i]);options.append((cost,cnt,int(q.ticks[-1]),q,row))
            cost,cnt,_,q,row=min(options,key=lambda x:x[:3])
            # Equal-cost alternative accepted, but identical routes not counted.
            accept=cost<=old or (mode=='weighted' and stall>=8 and cost<=old+2 and rng.random()<.20)
            if accept:routes[i]=q;m[i]=row;m[:,i]=row;accepts+=1
            events.append(dict(agent=i,before_weight=old,after_weight=cost,after_conflicts=cnt,accepted=accept))
        sc=route_score(routes,m)
        if sc<best[0]:
            best=(sc,routes.copy(),m.copy());stall=0
            if sc[0]<best_progress:best_progress=sc[0];update_progress()
        else:stall+=1
        # A conflict-component two-agent joint repair every few plateau steps:
        # replan both in each precedence order, checking exact global delta.
        if stall>0 and stall%6==0 and time.perf_counter()<cutoff-.05:
            pairs=np.argwhere(np.triu(m,1)>0)
            if len(pairs):
                a,b=map(int,pairs[int(rng.integers(len(pairs)))]);fixed={j:q for j,q in routes.items() if j not in (a,b)}
                for x,y in ((a,b),(b,a)):
                    if time.perf_counter()>cutoff-.035:break
                    p,_,_=one(x,fixed,.06)
                    if p is None:continue
                    q,_,_=one(y,{**fixed,x:p},.06)
                    if q is None:continue
                    trial=routes.copy();trial[x]=p;trial[y]=q;tm=m.copy()
                    for j in (x,y):
                        row=ev.row(trial,j,trial[j]);tm[j]=row;tm[:,j]=row
                    if route_score(trial,tm)<route_score(routes,m):routes,m=trial,tm
                    if route_score(routes,m)<best[0]:best=(route_score(routes,m),routes.copy(),m.copy());stall=0;update_progress()
                    break
    result=dict(instance=file.stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,graph_kind=graph_kind,status='failed',strict_success=False,graph_s=graph_s,init_s=init_s,search_s=time.perf_counter()-t0-graph_s-init_s,priority_planned=priority_planned,witness_init=witness_init,initial_conflicts=initial_conflicts,best_conflicts=best[0][0],candidate_plans=plans,rounds=rounds,accepts=accepts,max_conflict_weight=max_weight,stats=stats.tolist(),events=events)
    if best[0][0]==0:
        routes=best[1];p=pad([routes[i].samples for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:fcl_ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl_ok=False;result['validation_timeout']=True
        result['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);result.update(cert);result['continuous_certificate_s']=time.perf_counter()-tc
        good=bool(fcl_ok and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        result.update(fcl_ok=bool(fcl_ok),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
        if output and good:
            off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=stride,reverse=False)
    result['elapsed_s']=time.perf_counter()-t0
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=pathlib.Path);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--budget',type=float,default=5.);ap.add_argument('--absolute-deadline',type=float);ap.add_argument('--output');ap.add_argument('--progress');ap.add_argument('--graph',choices=['standard','lanes','lane_long'],default='lanes');ap.add_argument('--mode',choices=['weighted','unweighted'],default='weighted')
    a=ap.parse_args();print(json.dumps(solve_hybrid(a.file,a.seed,a.budget,a.absolute_deadline,a.output,a.progress,a.graph,a.mode)),flush=True)
