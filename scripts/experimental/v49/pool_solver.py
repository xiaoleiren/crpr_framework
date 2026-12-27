"""Conflict-driven route-column generation and exact compatibility selection.
A candidate is a complete timed path; sharing a robot or colliding creates an
incompatibility. Only all-agent independently certified assignments succeed.
"""
from schedule_solver import *
from schedule_solver import _load_config
from solver import initial_order,terminal_cut_load
from roadmap_probe import lib,fp
from ortools.sat.python import cp_model
import ctypes
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int
class Pool:
    def __init__(self,n,cfg,stride):
        self.n=n;self.cfg=cfg;self.stride=stride;self.owner=[];self.routes=[];self.edges=[];self.keys={};self.by=[[] for _ in range(n)];self.adj=[]
        self.diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    def conflict(self,p,q):
        return bool(lib.route_conflict(p.samples,len(p.samples),q.samples,len(q.samples),self.diam,self.cfg.a_max,self.cfg.dt,self.stride))
    def add(self,i,q):
        h=(i,q.ids.tobytes(),q.ticks.tobytes())
        if h in self.keys:return self.keys[h]
        k=len(self.routes);self.keys[h]=k
        # All paths individually legal; pair edge iff incompatible.
        self.adj.append(set())
        for j,p in enumerate(self.routes):
            if self.owner[j]!=i and self.conflict(p,q):self.edges.append((j,k));self.adj[j].add(k);self.adj[k].add(j)
        self.owner.append(i);self.routes.append(q);self.by[i].append(k)
        return k
    def select(self,limit,incumbent,seed):
        model=cp_model.CpModel();x=[model.NewBoolVar(f'x{i}') for i in range(len(self.routes))]
        for group in self.by:
            if group:model.AddAtMostOne([x[i] for i in group])
        for a,b in self.edges:model.AddBoolOr([x[a].Not(),x[b].Not()])
        model.Maximize(sum(x));selected=set(incumbent.values())
        for j,v in enumerate(x):model.AddHint(v,int(j in selected))
        sol=cp_model.CpSolver();sol.parameters.max_time_in_seconds=max(.001,limit);sol.parameters.num_search_workers=1;sol.parameters.random_seed=seed
        st=sol.Solve(model);out=incumbent.copy()
        if st in (cp_model.OPTIMAL,cp_model.FEASIBLE):
            q={self.owner[j]:j for j,v in enumerate(x) if sol.Value(v)}
            if len(q)>=len(out):out=q
        return out,dict(status=sol.StatusName(st),selected=len(out),columns=len(x),conflict_edges=len(self.edges),upper_bound=sol.BestObjectiveBound(),solver_s=sol.WallTime())
def solve_pool(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,graph_kind='lanes',repair_limit=8,select_interval=2):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    if graph_kind=='express':graph,*_=express_graph(env,s,g,cfg,bs)
    else:
        from solver import enhanced_build
        graph=enhanced_build(env,s,g,cfg,bs,.75,'lanes')
    cut=terminal_cut_load(graph,s,g,cfg.r_agent,details=True);order,score=initial_order(graph,s,g,cfg,'cut',cut)
    cutoff=deadline-(1.05 if n>=80 else .68);rng=np.random.default_rng(seed);pool=Pool(n,cfg,stride);routes={};best={}
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='route_column_selection',strict_success=False,status='failed',cap_ticks=cap,graph_kind=graph_kind,events=[],selection=[],graph_s=time.perf_counter()-t0)
    calls=0;exchange_seen=set();miss_count=np.zeros(n,int);failures=[]
    def one(i,fixed,limit=.11):
        nonlocal calls
        keys=list(fixed);q,st,rc,votes=native_plan(graph,i,n,cap,stride,{j:pool.routes[k] for j,k in fixed.items()},cfg,min(cutoff,time.perf_counter()+limit),sipp=True)
        calls+=1
        if q is None:return None,rc,keys,votes
        return pool.add(i,q),rc,keys,votes
    # Every agent receives one request before spending time on the last few.
    for i in order:
        if time.perf_counter()>cutoff-.05:break
        k,rc,keys,votes=one(i,routes)
        if k is not None:routes[i]=k
        else:failures.append([i,int(rc),len(routes)])
    best=routes.copy();r['initial_agents']=len(best)
    j=0
    while len(best)<n and time.perf_counter()<cutoff-.06:
        j+=1;missing=[i for i in order if i not in routes]
        if not missing:best=routes.copy();break
        i=min(missing,key=lambda i:(miss_count[i],-score[i]));miss_count[i]+=1
        # Try a previously generated column with a small exact witness set.
        # This directly uses pair conflict evidence, rather than approximate
        # collision votes accumulated during a failed single-agent search.
        vals=set(routes.values());choices=[]
        for col in pool.by[i]:
            blockers=pool.adj[col]&vals
            sig=(col,tuple(sorted(blockers)))
            if sig not in exchange_seen:choices.append((len(blockers),int(pool.routes[col].ticks[-1]),col,blockers,sig))
        if choices:
            _,_,col,bs_,sig=min(choices,key=lambda x:(x[0],x[1],x[2]))
            if len(bs_)<=repair_limit:
                exchange_seen.add(sig);trial={a:p for a,p in routes.items() if p not in bs_};trial[i]=col
                rem=[pool.owner[b] for b in bs_]
                for a in sorted(rem,key=lambda a:-score[a]):
                    if time.perf_counter()>cutoff-.03:break
                    kk,*_=one(a,trial,.10)
                    if kk is not None:trial[a]=kk
                r['events'].append(dict(missing=i,exchange_column=col,removed=rem,before=len(routes),after=len(trial),pool=len(pool.routes)))
                if len(trial)>=len(routes):routes=trial
                if len(routes)>len(best):best=routes.copy()
                if len(best)==n:break
        if i in routes:continue
        k,rc,keys,votes=one(i,routes,.07)
        if k is not None:routes[i]=k
        else:
            rank=np.array(votes,float);critical=np.array([cut[n+a,i] for a in keys],float);rank+=critical*(rank.max(initial=0)+1)
            # Expand only where no full assignment has yet been found.
            count=min(len(keys),2+(miss_count[i]-1)%max(1,repair_limit-1))
            if count:
                top=np.argsort(-rank,kind='stable')[:min(len(keys),max(count,2*count))]
                sel=rng.choice(top,count,replace=False);sel[0]=int(np.argmax(rank));rem=[keys[t] for t in np.unique(sel)]
                trial={a:p for a,p in routes.items() if a not in rem}
                seq=[i]+sorted(rem,key=lambda a:-score[a])
                if j%4==0:rng.shuffle(seq)
                for a in seq:
                    if time.perf_counter()>cutoff-.03:break
                    c,*_=one(a,trial,.09)
                    if c is not None:trial[a]=c
                accept=len(trial)>=len(routes) and (i in trial or len(trial)>len(routes))
                r['events'].append(dict(missing=i,removed=rem,before=len(routes),after=len(trial),accepted=accept,pool=len(pool.routes)))
                if accept:routes=trial
        if len(routes)>len(best):best=routes.copy()
        if j%select_interval==0 and time.perf_counter()<cutoff-.10:
            # Keep all alternatives, including from rejected repairs.
            routes,log=pool.select(min(.18,max(.01,cutoff-time.perf_counter()-.03)),best,seed+j)
            r['selection'].append(log)
            if len(routes)>=len(best):best=routes.copy()
        if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),n_columns=len(pool.routes),calls=calls,iterations=j)))
    # Final compatibility check is independent of the native planner's
    # temporary reservation graph.
    if len(best)==n:
        sol={i:pool.routes[k] for i,k in best.items()}
        r['solution_ticks']=max(int(q.ticks[-1]) for q in sol.values())
        if r['solution_ticks']<=cap:validate_save(sol,graph,d,cfg,stride,deadline,output,r)
    r.update(max_agents_planned=len(best),columns=len(pool.routes),incompatibilities=len(pool.edges),candidate_plans=calls,iterations=j,owner_coverage=sum(bool(x) for x in pool.by),failures=failures,elapsed_s=time.perf_counter()-t0)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--graph',choices=['lanes','express'],default='lanes');a.add_argument('--repair-limit',type=int,default=8);a.add_argument('--select-interval',type=int,default=2);x=a.parse_args()
    print(json.dumps(solve_pool(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.graph,x.repair_limit,x.select_interval)),flush=True)
