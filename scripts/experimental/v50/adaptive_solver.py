"""V50 experimental adaptation of the V49 archive solver. V49 unchanged."""
import pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/'v49'))
from pool_solver import *
from pool_solver import _load_config
from solver import enhanced_build
from local_columns import local_columns
from reverse_time import reverse_graph,reverse_plan
from direction_policy import DirectionPolicy,certificate_matrix,contact_matrix
from cut_certificate import certificate
from reverse_cache import ReverseReservationCache
def solve_archive(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,graph_kind='lanes',phase_fraction=.58,variants=True,local=False,mixed=False,policy_mode="adaptive",first_pass=False,cache_reverse=False,coverage_budget=False):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph=express_graph(env,s,g,cfg,bs)[0] if graph_kind=='express' else enhanced_build(env,s,g,cfg,bs,.75,'lanes')
    rgraph,perm=reverse_graph(graph,n)
    cut=terminal_cut_load(graph,s,g,cfg.r_agent,details=True);base_order,score=initial_order(graph,s,g,cfg,'cut',cut)
    cutoff=deadline-(1.05 if n>=80 else .68);phase=t0+(cutoff-t0)*phase_fraction
    policy=None;cert=None
    if policy_mode in ('adaptive','causal'):
        cert=certificate_matrix(n,certificate(file)['certificates'])
    if policy_mode=='adaptive':
        contacts=contact_matrix(graph,n,cfg.r_agent,shortest)
        policy=DirectionPolicy(cut,cert,contacts)
    rng=np.random.default_rng(seed);pool=Pool(n,cfg,stride);routes={};best={};archive=[];hashes=set();events=[];calls=0
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v50_adaptive_archive',direction_policy=policy_mode,first_pass=first_pass,coverage_budget=coverage_budget,strict_success=False,status='failed',cap_ticks=cap,graph_kind=graph_kind,graph_s=time.perf_counter()-t0,selection=[],events=events)
    reversal=ReverseReservationCache(graph,rgraph,perm,cap,stride,cfg) if cache_reverse else None
    direction_log=[];ever_planned=set()
    def one(i,fixed,until,limit=.14):
        nonlocal calls
        if policy is not None: backwards, start_score, goal_score=policy.select(i,fixed,calls)
        else:
            backwards, start_score, goal_score=(mixed and calls%4==3),None,None
            if policy_mode=='causal':
                outstanding=np.ones(n,bool);outstanding[list(fixed)]=False;outstanding[i]=False
                start_score=int(cert[i,outstanding].sum());goal_score=int(cert[n+i,outstanding].sum())
                # Preserve V49 cadence for first-time requests. Override only
                # a previously planned/released terminal owner with a
                # continuous separator witness involving a missing demand.
                if i in ever_planned and start_score!=goal_score and min(start_score,goal_score)==0:
                    backwards=goal_score>0
        if backwards:
            limit_deadline=min(until,time.perf_counter()+limit)
            p,st,rc,votes=(reversal.plan(i,n,fixed,limit_deadline) if reversal is not None else reverse_plan(graph,rgraph,perm,i,n,cap,stride,fixed,cfg,limit_deadline))
        else:
            p,st,rc,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(until,time.perf_counter()+limit),sipp=True)
        calls+=1
        if policy is not None:policy.record(i,backwards,p is not None)
        direction_log.append(dict(agent=int(i),reverse=bool(backwards),start_score=start_score,goal_score=goal_score,success=p is not None,rc=int(rc),fixed=len(fixed)))
        if p is not None:
            ever_planned.add(i)
            key=(i,p.ids.tobytes(),p.ticks.tobytes())
            if key not in hashes:hashes.add(key);archive.append((i,p))
        return p,rc,list(fixed),votes
    def greedy(routes,order,until,local_seed):
        nonlocal best
        stall=repairs=0;mem={};rng=np.random.default_rng(local_seed)
        while order and time.perf_counter()<until-.015:
            i=order.pop(0)
            if i in routes:continue
            p,rc,keys,votes=one(i,routes,until)
            if p is not None:routes[i]=p
            else:
                stall+=1;mem[i]={a:int(v) for a,v in zip(keys,votes) if v>0}
                if keys and time.perf_counter()<until-.05:
                    repairs+=1;k=min(len(keys),2+(stall//3)%6);missing=[i]
                    if stall>=3:
                        missing+=[a for a in order if a not in routes and a!=i][:min(3,1+stall//5)]
                        votes=np.maximum(votes,np.array([sum(mem.get(a,{}).get(key,0) for a in missing) for key in keys]))
                        k=min(len(keys),k+len(missing)-1)
                    critical=np.array([sum(cut[n+a,b] for b in missing) for a in keys]);votes=votes.astype(float)+critical*(float(votes.max(initial=0))+1)
                    top=np.argsort(-votes)[:min(len(keys),max(k,2*k))];sel=rng.choice(top,k,replace=False)
                    if np.max(votes)>0:sel[0]=int(np.argmax(votes));sel=np.unique(sel)
                    rem=[keys[j] for j in sel];trial={a:p for a,p in routes.items() if a not in rem}
                    seq=missing+sorted(rem,key=lambda a:-score[a])
                    if repairs%4==0:rng.shuffle(seq)
                    for j in seq:
                        if time.perf_counter()>=until-.015:break
                        p,*_=one(j,trial,until)
                        if p is not None:trial[j]=p
                    accept=len(trial)>=len(routes) and (i in trial or len(trial)>len(routes))
                    events.append(dict(missing=i,removed=rem,before=len(routes),after=len(trial),accepted=accept))
                    if accept:
                        routes=trial;order=[a for a in order if a not in routes]
                        for a in rem:
                            if a not in routes and a not in order:order.append(a)
                if i not in routes:order.append(i)
            if len(routes)>len(best):
                best=routes.copy();stall=0
                if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),columns=len(archive),calls=calls)))
            if len(best)==n:break
        return routes
    if first_pass or coverage_budget:
        # Coverage before repair: do not repeatedly spend the budget on
        # the first blocked robot while others have never been attempted.
        attempted=0
        cover_until=t0+(cutoff-t0)*.85 if coverage_budget else phase
        for k,i in enumerate(base_order):
            if time.perf_counter()>=cover_until-.015:break
            if coverage_budget:
                # Amortize remaining search time over unattempted demands.
                # No worst-case guarantee; every call shares one absolute wall deadline.
                limit=min(.14,max(.002,(cover_until-time.perf_counter())/(n-k)))
            else:limit=.14
            p,*_=one(i,routes,cover_until,limit);attempted+=1
            if p is not None:routes[i]=p
        best=routes.copy();r['initial_attempted']=attempted;r['initial_planned']=len(best)
    if len(best)<n:routes=greedy(routes,[i for i in base_order if i not in routes],cutoff-.15 if coverage_budget else phase,seed)
    r['greedy_agents']=len(best);r['greedy_columns']=len(archive)
    if len(best)<n and (not coverage_budget or time.perf_counter()<cutoff-.20):
        if local:
            r['local_selection']=[]
            q=local_columns(graph,cfg,stride,cap,best,archive,min(cutoff-.06,time.perf_counter()+.95),seed,r['local_selection'],n)
            if len(q)>len(best):best=q;routes=q.copy()
        # Compatibility model is constructed only after greedy candidates exist.
        # Seed with the same greedy incumbent before exploring archived trials.
        idx={i:pool.add(i,p) for i,p in best.items()}
        for i,p in archive:
            if time.perf_counter()>cutoff-.20:break
            pool.add(i,p)
        idx,log=pool.select(min(.20,max(.001,cutoff-time.perf_counter()-.1)),idx,seed);r['selection'].append(log)
        routes={i:pool.routes[j] for i,j in idx.items()}
        if len(routes)>len(best):best=routes.copy()
        # Temporally shifted columns are generated for missing candidates.
        if variants and len(best)<n:
            for i in [i for i in base_order if i not in routes]:
                vals=set(idx.values())
                cs=sorted(pool.by[i],key=lambda c:len(pool.adj[c]&vals))[:3]
                for col in cs:
                    q=pool.routes[col]
                    for delay in (1,2,4,8,12,20,-1,-2,-4,-8):
                        if time.perf_counter()>cutoff-.18:break
                        if delay>0:
                            if q.ticks[-1]+delay>cap:continue
                            ids=np.r_[q.ids[0],q.ids];ticks=np.r_[0,q.ticks+delay]
                        else:
                            if len(q.ids)<3 or q.ids[0]!=q.ids[1] or q.ticks[1]+delay<=0:continue
                            ids=q.ids.copy();ticks=q.ticks.copy();ticks[1:]+=delay
                        new=Route(ids.astype(np.int32),ticks.astype(np.int32),expand(graph[0],ids,ticks,stride,cfg));pool.add(i,new)
            if time.perf_counter()<cutoff-.12:
                idx,log=pool.select(min(.18,max(.001,cutoff-time.perf_counter()-.07)),idx,seed+1);r['selection'].append(log);routes={i:pool.routes[j] for i,j in idx.items()}
                if len(routes)>len(best):best=routes.copy()
        # Continue the established low-level repair from globally selected
        # columns rather than discarding all rejected candidates.
        if len(best)<n:routes=greedy(routes,[i for i in base_order if i not in routes],cutoff-.12,seed+1)
        if len(best)<n and time.perf_counter()<cutoff-.03:
            idx={i:pool.add(i,p) for i,p in best.items()}
            for i,p in archive:
                if time.perf_counter()>cutoff-.05:break
                pool.add(i,p)
            idx,log=pool.select(min(.10,max(.001,cutoff-time.perf_counter())),idx,seed+2);r['selection'].append(log)
            if len(idx)>len(best):best={i:pool.routes[j] for i,j in idx.items()}
    if len(best)==n:
        r['solution_ticks']=max(int(q.ticks[-1]) for q in best.values())
        if r['solution_ticks']<=cap:validate_save(best,graph,d,cfg,stride,deadline,output,r)
    if reversal is not None:r['reverse_cache']=dict(hits=reversal.hits,misses=reversal.misses,build_s=reversal.build_s)
    r['direction_log']=direction_log
    r['direction_counts']={k:sum(x['reverse']==v for x in direction_log) for k,v in [('forward',False),('reverse',True)]}
    r.update(max_agents_planned=len(best),archive_columns=len(archive),pool_columns=len(pool.routes),candidate_plans=calls,elapsed_s=time.perf_counter()-t0)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--graph',choices=['lanes','express'],default='lanes');a.add_argument('--phase-fraction',type=float,default=.58);a.add_argument('--no-variants',action='store_true');a.add_argument('--local',action='store_true');a.add_argument('--mixed',action='store_true');a.add_argument('--policy',choices=['adaptive','periodic','forward','causal'],default='adaptive');a.add_argument('--first-pass',action='store_true');a.add_argument('--cache-reverse',action='store_true');a.add_argument('--coverage-budget',action='store_true');x=a.parse_args()
    print(json.dumps(solve_archive(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.graph,x.phase_fraction,not x.no_variants,x.local,x.policy in ("periodic","causal"),x.policy,x.first_pass,x.cache_reverse,x.coverage_budget)),flush=True)
