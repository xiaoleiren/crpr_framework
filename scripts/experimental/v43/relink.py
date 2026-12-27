"""Experimental whole-assignment path relinking and matched random recombination.
Agents always have routes (possibly colliding); exact objective counts pairs,
never incomplete agents as successes. The archive and move space are explicit:
replace the complete time-parameterized route of one robot by that from a guide.
"""
from __future__ import annotations
import argparse, hashlib, itertools
from solver import *
from scripts.run_benchmark import _load_config
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int

def route_key(r):
    if not hasattr(r,'_key'):r._key=hashlib.blake2b(r.ids.tobytes()+r.ticks.tobytes(),digest_size=12).digest()
    return r._key

def signature(routes):
    return tuple(route_key(routes[i]) for i in range(len(routes)))

def distance(a,b):
    return sum(x!=y for x,y in zip(a,b))

class Evaluator:
    def __init__(self,cfg,stride):
        self.cfg=cfg;self.stride=stride;self.pair_calls=0;self.row_evaluations=0
        self.diameter=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
        self.cache={}
    def hit(self,a,b):
        self.pair_calls+=1
        ka,kb=route_key(a),route_key(b);key=(ka,kb) if ka<kb else (kb,ka)
        if key in self.cache:return self.cache[key]
        # Conservative whole-route box screen; no change to collision definition.
        p,q=a.samples,b.samples
        if not hasattr(a,"_bounds"):a._bounds=(p.min(axis=0),p.max(axis=0))
        if not hasattr(b,"_bounds"):b._bounds=(q.min(axis=0),q.max(axis=0))
        if np.any(a._bounds[1]+self.diameter<b._bounds[0]) or np.any(b._bounds[1]+self.diameter<a._bounds[0]):
            res=0
        else:res=lib.route_conflict(p,len(p),q,len(q),self.diameter,self.cfg.a_max,self.cfg.dt,self.stride)
        if len(self.cache)>100000:self.cache.clear()
        self.cache[key]=res
        return res
    def row(self,routes,i,new):
        self.row_evaluations+=1
        return np.array([0 if i==j else self.hit(new,routes[j]) for j in range(len(routes))],np.int32)
    def matrix(self,routes):
        n=len(routes);m=np.zeros((n,n),np.int32)
        for i in range(n):
            for j in range(i):m[i,j]=m[j,i]=self.hit(routes[i],routes[j])
        return m
    def delta(self,routes,m,i,new):
        row=self.row(routes,i,new)
        return int(m.sum()//2-m[i].sum()+row.sum()),row

def route_score(routes,m):
    return (int(m.sum()//2),max(int(r.ticks[-1]) for r in routes.values()),sum(int(r.ticks[-1]) for r in routes.values()))

class Archive:
    def __init__(self,capacity=6):self.capacity=capacity;self.items=[]
    def insert(self,routes,m):
        sig=signature(routes)
        if any(x[1]==sig for x in self.items):return False
        score=route_score(routes,m)
        self.items.append((score,sig,routes.copy(),m.copy()))
        self.items.sort(key=lambda x:x[0])
        # Keep strongest and diverse near-elites rather than identical local steps.
        if len(self.items)>self.capacity:
            elite=self.items[0]
            candidates=self.items[1:]
            # remove weak or closest-to-stronger item; score order breaks ties.
            near=[min(distance(x[1],y[1]) for y in self.items[:k+1]) for k,x in enumerate(candidates)]
            worst=min(range(len(candidates)),key=lambda k:(near[k],-k))
            self.items.pop(worst+1)
        return True
    def guide(self,routes,rng):
        sig=signature(routes);valid=[x for x in self.items if x[1]!=sig]
        if not valid:return None
        # Choose a distant guide among top half when available.
        valid=valid[:max(1,(len(valid)+1)//2)]
        return max(valid,key=lambda x:distance(sig,x[1]))

def recombine(routes,m,archive,ev,rng,mode,cutoff,steps=3,width=4):
    """PR: substitutions from one fixed guide monotonically decrease Hamming
    distance. Random: equally many candidate substitutions from archive donors,
    same evaluator and best-of-width rule, but no fixed guide or path property.
    Both return the best visited assignment, not necessarily final assignment.
    """
    current=routes.copy();cm=m.copy();best=(route_score(current,cm),current.copy(),cm.copy())
    guide=archive.guide(current,rng);events=[]
    if guide is None:return best[1],best[2],events
    gs=guide[1];g=guide[2]
    for _ in range(steps):
        if time.perf_counter()>=cutoff:break
        sig=signature(current)
        choices=[]
        if mode=='relink':
            ids=np.flatnonzero([x!=y for x,y in zip(sig,gs)])
            if len(ids): choices=[(int(i),g[int(i)]) for i in rng.choice(ids,size=min(width,len(ids)),replace=False)]
        else:
            # Same width as the directed variant for the current guide-distance;
            # donors are selected independently, not a directed traversal.
            differing=distance(sig,gs);pool=[(i,x[2][i]) for x in archive.items for i in range(len(current)) if x[1][i]!=sig[i]]
            if pool and differing:
                choices=[pool[int(k)] for k in rng.choice(len(pool),size=min(width,differing,len(pool)),replace=False)]
        if not choices:break
        evaluated=[]
        for i,r in choices:
            if time.perf_counter()>=cutoff:break
            score,row=ev.delta(current,cm,i,r);evaluated.append((score,int(i),r,row))
        if not evaluated:break
        _,i,r,row=min(evaluated,key=lambda x:x[0])
        pre=distance(signature(current),gs);current[i]=r;cm[i]=row;cm[:,i]=row
        post=distance(signature(current),gs)
        if mode=='relink' and post!=pre-1:raise AssertionError('nonmonotonic relinking')
        sc=route_score(current,cm)
        events.append(dict(agent=i,guide_distance_before=pre,guide_distance_after=post,candidate_evaluations=len(evaluated),conflicts=sc[0]))
        if sc<best[0]:best=(sc,current.copy(),cm.copy())
    return best[1],best[2],events

def temporal_move(routes,m,i,ev,graph,cfg,stride,cap,cutoff):
    """Wait at existing rest point, then resume unchanged analytic primitives.
    Candidate acceptance evaluates exact global pair delta; no wait at a goal
    is treated as removing goal occupancy."""
    r=routes[i];neighbors=np.flatnonzero(m[i]);best=None
    if not len(neighbors):return None
    # Find first sampled collision or nearest approach on a swept-only pair,
    # and choose nearby preceding rest stops. This is guidance, not acceptance.
    first=len(r.samples)-1
    for j in neighbors[:4]:
        q=routes[int(j)].samples;H=max(len(q),len(r.samples))
        a=r.samples[np.minimum(np.arange(H),len(r.samples)-1)]
        b=q[np.minimum(np.arange(H),len(q)-1)]
        dd=np.linalg.norm(a-b,axis=1)
        hits=np.flatnonzero(dd<ev.diameter)
        first=min(first,int(hits[0] if len(hits) else np.argmin(dd)))
    k=max(0,min(len(r.ids)-2,np.searchsorted(r.ticks,first/stride,side='right')-1))
    stops=sorted(set([0,k,max(0,k-1)]))
    for pos in stops:
        for delay in (1,2,4,8):
            if time.perf_counter()>=cutoff or r.ticks[-1]+delay>cap:break
            ids=np.insert(r.ids,pos+1,r.ids[pos]).astype(np.int32)
            ticks=np.insert(r.ticks,pos+1,r.ticks[pos]+delay).astype(np.int32);ticks[pos+2:]+=delay
            trial=Route(ids,ticks,expand(graph[0],ids,ticks,stride,cfg))
            sc,row=ev.delta(routes,m,i,trial)
            if best is None or sc<best[0]:best=(sc,trial,row)
    return best

def solve_assignment(file,seed=0,budget=5.,mode='relink',graph_kind='standard',output=None,absolute_deadline=None):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=stride*cfg.dt
    graph=enhanced_build(env,s,g,cfg,bs,.75,graph_kind);cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    rng=np.random.default_rng(seed);order,score=initial_order(graph,s,g,cfg,'traffic')
    cutoff=deadline-(.9 if n>=80 else .65);ev=Evaluator(cfg,stride);archive=Archive();stats=np.zeros(4,np.int64);plans=0;repairs=0;accepted=0;relinks=0;relink_improved=0;events=[]
    def one(i,fixed,limit=.10):
        nonlocal stats,plans
        p,st,code,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),sipp=True)
        stats+=st;plans+=1;return p,code,votes
    # Start with independent shortest (static) routes, then greedily decode
    # a priority solution under exactly the same reservations. Fill unresolved
    # with original routes, explicitly allowing conflicts in search states.
    initial={}
    xy,off,nb,du=graph
    costs,parents=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=np.arange(n),return_predecessors=True,directed=False)
    for i in range(n):
        j=i+n;ids=[j]
        if not np.isfinite(costs[i,j]) or costs[i,j]>cap:return dict(instance=file.stem,mode=mode,status='static_failure',strict_success=False,elapsed_s=time.perf_counter()-t0)
        while j!=i:
            j=int(parents[i,j]);ids.append(j)
        ids=np.array(ids[::-1],np.int32);ticks=np.rint(costs[i,ids]).astype(np.int32)
        initial[i]=Route(ids,ticks,expand(xy,ids,ticks,stride,cfg))
    independent=ev.matrix(initial);archive.insert(initial,independent)
    routes={}
    initial_cut=min(cutoff-.10,t0+(deadline-t0)*.48)
    for i in order:
        if time.perf_counter()>=initial_cut:break
        p,_,_=one(i,routes,.14)
        if p is not None:routes[i]=p
    priority_planned=len(routes)
    for i,p in initial.items():routes.setdefault(i,p)
    m=ev.matrix(routes);archive.insert(routes,m)
    best=(route_score(routes,m),routes.copy(),m.copy())
    if route_score(initial,independent)<best[0]:best=(route_score(initial,independent),initial.copy(),independent.copy())
    graph_s=time.perf_counter()-t0
    stall=0;temporal_candidates=0;temporal_accepts=0
    while best[0][0]>0 and time.perf_counter()<cutoff-.025:
        repairs+=1
        if repairs%4==0 and mode in ('relink','random') and len(archive.items)>1:
            relinks+=1
            new,nm,re=recombine(routes,m,archive,ev,rng,mode,cutoff,steps=3,width=4)
            if route_score(new,nm)<route_score(routes,m):relink_improved+=1;routes,m=new,nm
            events.append(dict(kind=mode,moves=re,score=route_score(routes,m)))
        else:
            # Conflict-connected neighbourhood, with growing size after stall.
            deg=m.sum(axis=1);conf=np.flatnonzero(deg>0)
            if not len(conf):break
            i=int(rng.choice(conf,p=deg[conf]/deg[conf].sum()))
            if repairs%2==1:
                before=ev.row_evaluations
                candidate=temporal_move(routes,m,i,ev,graph,cfg,stride,cap,min(cutoff,time.perf_counter()+.045))
                temporal_candidates+=ev.row_evaluations-before
                if candidate is not None and candidate[0]<m.sum()//2:
                    _,new,row=candidate;routes[i]=new;m[i]=row;m[:,i]=row
                    temporal_accepts+=1;archive.insert(routes,m)
                    sc=route_score(routes,m)
                    if sc<best[0]:best=(sc,routes.copy(),m.copy());stall=0
                    events.append(dict(kind='temporal',agent=i,score=sc))
                    continue
            k=min(n,3+(stall//3)%9);selected=[i]
            while len(selected)<k:
                w=m[selected].sum(axis=0).astype(float);w[selected]=0
                # Include nearby spatial blockers (even those without a current collision)
                if w.sum()==0:
                    eligible=np.setdiff1d(np.arange(n),selected);near=np.linalg.norm(s[eligible]-s[i],axis=1)+np.linalg.norm(g[eligible]-g[i],axis=1)
                    j=int(eligible[np.argmin(near)])
                else:j=int(rng.choice(n,p=w/w.sum()))
                selected.append(j)
            fixed={j:r for j,r in routes.items() if j not in selected};trial=routes.copy();tm=m.copy()
            seq=sorted(selected,key=lambda j:(-deg[j],-score[j]))
            if repairs%3==0:rng.shuffle(seq)
            nsuccess=0
            for j in seq:
                if time.perf_counter()>=cutoff-.02:break
                p,code,votes=one(j,fixed,.09)
                if p is None and fixed and time.perf_counter()<cutoff-.025:
                    # Soft-search fallback: drop up to 2 dominant blockers
                    # for candidate generation only; reevaluate against all.
                    keys=list(fixed);top=np.argsort(-votes)[:min(2,len(keys))]
                    relax={a:r for a,r in fixed.items() if a not in {keys[int(x)] for x in top}}
                    p,_,_=one(j,relax,.07)
                if p is not None:
                    _,row=ev.delta(trial,tm,j,p);trial[j]=p;tm[j]=row;tm[:,j]=row;fixed[j]=p;nsuccess+=1
            sc=route_score(trial,tm);prev=route_score(routes,m)
            archive.insert(trial,tm)
            # Accept nonworse or bounded diversification at stall. Full
            # incumbent always preserved independently of current state.
            accept=sc<=prev or (stall>=5 and sc[0]<=prev[0]+1 and rng.random()<.25)
            if accept:routes,m=trial,tm;accepted+=1
            events.append(dict(kind='repair',selected=selected,before=prev,after=sc,accepted=accept,replanned=nsuccess))
        sc=route_score(routes,m)
        if sc<best[0]:best=(sc,routes.copy(),m.copy());stall=0
        else:stall+=1
        archive.insert(routes,m)
        if stall>=12 and len(archive.items)>1:
            item=archive.items[int(rng.integers(min(3,len(archive.items))))];routes,m=item[2].copy(),item[3].copy();stall=0
    result=dict(instance=file.stem,seed=seed,mode=mode,graph_kind=graph_kind,instance_hash=d['instance_hash'],status='failed',strict_success=False,
        priority_planned=priority_planned,initial_conflicts=int(independent.sum()//2),best_conflicts=best[0][0],candidate_plans=plans,
        repairs=repairs,accepted_repairs=accepted,temporal_candidates=temporal_candidates,temporal_accepts=temporal_accepts,relink_calls=relinks,relink_improved=relink_improved,archive_size=len(archive.items),
        pair_calls=ev.pair_calls,row_evaluations=ev.row_evaluations,stats=stats.tolist(),events=events,initialization_s=graph_s,search_s=time.perf_counter()-t0-graph_s)
    if best[0][0]==0:
        routes=best[1];p=pad([routes[i].samples for i in range(n)])
        tv=time.perf_counter();v=validate_trajectory(p,s,g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try:ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:ok=False
        result['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);result.update(cert);result['continuous_certificate_s']=time.perf_counter()-tc
        elapsed=time.perf_counter()-t0
        success=bool(ok and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        result.update(strict_success=success,fcl_ok=ok,status='success' if success else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
        if success and output:
            off=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
                primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=stride,reverse=False)
    result['elapsed_s']=time.perf_counter()-t0
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=pathlib.Path);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--budget',type=float,default=5.);ap.add_argument('--mode',choices=['lns','relink','random'],default='relink');ap.add_argument('--graph',default='standard');ap.add_argument('--output');ap.add_argument('--absolute-deadline',type=float)
    a=ap.parse_args();print(json.dumps(solve_assignment(a.file,a.seed,a.budget,a.mode,a.graph,a.output,a.absolute_deadline)),flush=True)
