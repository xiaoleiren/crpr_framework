"""Reservation-aware conflict-directed subset repair.
Keeps all unaffected routes fixed; unfinished agents never count as solved.
This is an independent repair mechanism, NOT original MAPF-LNS2 or CR-PR.
"""
from roadmap_probe import *
from scripts.run_benchmark import _load_config

def solve(file,seed=0,budget=5.,spacing=.75,density_horizon=False):
    t0=time.perf_counter();deadline=t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=25;bin_s=cfg.dt*stride
    graph=build(env,s,g,cfg,bin_s,spacing); graph_s=time.perf_counter()-t0
    headway=max(10.,n*2*cfg.r_agent/cfg.v_max) if density_horizon else 10.
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+headway)/bin_s)
    rng=np.random.default_rng(seed)
    deg=np.array([np.sum(graph[2][graph[1][i]:graph[1][i+1]]>=2*n) for i in range(2*n)])
    score=np.log1p(deg[n:])-np.log1p(deg[:n])
    order=np.lexsort((-np.linalg.norm(s-g,axis=1),-score)).tolist()
    routes={};best={};stats=np.zeros(4,np.int64);attempts=repairs=accepts=0;replanned=0;fail=[]
    cutoff=deadline-.65
    def one(i,fixed):
        nonlocal stats,replanned
        keys=list(fixed);p,st,code,votes=plan_one(graph,i,n,cap,stride,[fixed[k] for k in keys],cfg,min(cutoff,time.perf_counter()+.18));stats+=st;replanned+=1
        return p,code,keys,votes
    while order and time.perf_counter()<cutoff-.015:
        i=order.pop(0)
        if i in routes:continue
        attempts+=1
        p,code,keys,votes=one(i,routes)
        if p is not None:
            routes[i]=p
        else:
            fail.append((i,code,len(routes)))
            if keys and time.perf_counter()<cutoff-.05:
                # Conflict votes directly identify which current routes made
                # the failed search infeasible. Expand subset on repeated stall.
                repairs+=1
                k=min(len(keys),2+repairs%4)
                top=np.argsort(-votes)[:min(len(keys),max(k,2*k))]
                selected=rng.choice(top,size=k,replace=False)
                if np.max(votes)>0:selected[0]=int(np.argmax(votes));selected=np.unique(selected)
                rem=[keys[j] for j in selected]
                trial={a:p for a,p in routes.items() if a not in rem}
                seq=[i]+sorted(rem,key=lambda a:-score[a])
                if repairs%3==0:rng.shuffle(seq)
                for j in seq:
                    if time.perf_counter()>=cutoff-.015:break
                    p,_,_,_=one(j,trial)
                    if p is not None:trial[j]=p
                if len(trial)>=len(routes) and (i in trial or len(trial)>len(routes)):
                    routes=trial;accepts+=1
                    order=[a for a in order if a not in routes]
                    for a in rem:
                        if a not in routes and a not in order:order.append(a)
            if i not in routes:order.append(i)
        if len(routes)>len(best):best=routes.copy()
    result=dict(instance=file.stem,seed=seed,mode='conflict_subset',spacing=spacing,density_horizon=density_horizon,horizon_s=cap*bin_s,status='failed',graph_s=graph_s,search_s=time.perf_counter()-t0-graph_s,
                max_agents_planned=len(best),attempts=attempts,subset_repairs=repairs,subset_accepts=accepts,candidate_plans=replanned,stats=stats.tolist(),failures=fail[:20])
    if len(best)==n:
        p=pad([best[i] for i in range(n)]);tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try: fcl_ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl_ok=False;result['validation_timeout']=True
        elapsed=time.perf_counter()-t0; good=bool(fcl_ok and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and elapsed<=budget)
        result.update(fcl_ok=bool(fcl_ok),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p),fcl_validation_s=time.perf_counter()-tf)
        if good:np.savez_compressed(here/f'{file.stem}_subset_{seed}_{spacing}_{int(density_horizon)}.npz',paths=p,instance_hash=d['instance_hash'],dt=cfg.dt)
    else:elapsed=time.perf_counter()-t0
    result['elapsed_s']=elapsed
    return result
if __name__=='__main__':
    for f in sys.argv[1:]:print(json.dumps(solve(pathlib.Path(f))),flush=True)
