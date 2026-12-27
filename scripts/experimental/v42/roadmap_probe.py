"""Diagnostic strict motion planning on a continuous visibility roadmap.
Native time-expanded search, not CR-PR or CCBS. All final output checks
are the unmodified V41 FCL and independent validator.
"""
from __future__ import annotations
import ctypes,pathlib,sys,time,json,math
import numpy as np
from scipy.spatial import cKDTree
from src.geometry import Circle,compute_makespan
from src.validation import _reference_distances,validate_trajectory
from src.instances import load_instance,environment_from_instance
from src.fcl_backend import FCLOracle
from src.objective import sum_of_costs
from src.config import CRPRConfig
from scripts.run_benchmark import _load_config
here=pathlib.Path(__file__).parent
lib=ctypes.CDLL(str(here/'kernel.so'))
fp=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
lp=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
lib.roadmap_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,fp,ctypes.c_int,ctypes.c_int,ctypes.c_int,ip,ip,lp,ip]
lib.roadmap_plan.restype=ctypes.c_int

def clearance(a,b,env,r):
    good=np.ones(len(a),bool)
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    for o in env.obstacles:
        ix=np.flatnonzero(good&np.all(hi>=np.array([o.xmin-r,o.ymin-r]),axis=1)&np.all(lo<=np.array([o.xmax+r,o.ymax+r]),axis=1))
        if len(ix):
            good[ix]=_reference_distances(a[ix],b[ix],o)>=r-1e-12
    return good

def build(env,s,g,cfg,bin_s,spacing=.75):
    r=cfg.r_agent
    xs=np.arange(r,env.width-r+1e-9,spacing);ys=np.arange(r,env.height-r+1e-9,spacing)
    grid=np.stack(np.meshgrid(xs,ys,indexing='xy'),axis=-1).reshape(-1,2)
    grid=grid[clearance(grid,grid,env,r)]
    nodes=np.ascontiguousarray(np.concatenate([s,g,grid]))
    tree=cKDTree(nodes)
    pairs=tree.query_pairs(spacing*3.05,output_type='ndarray')
    # Long direct start-goal edges only if geometrically valid.
    pairs=np.concatenate((pairs,np.stack((np.arange(len(s)),np.arange(len(s))+len(s)),axis=1)))
    pairs=np.unique(pairs,axis=0)
    pairs=pairs[clearance(nodes[pairs[:,0]],nodes[pairs[:,1]],env,r)]
    pair=np.concatenate((pairs,pairs[:,::-1]));pair=pair[np.lexsort((pair[:,1],pair[:,0]))]
    length=np.linalg.norm(nodes[pair[:,0]]-nodes[pair[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(length*cfg.a_max));tr=v/cfg.a_max
    T=2*tr+np.divide(np.maximum(0,length-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    dur=np.maximum(1,np.ceil(T/bin_s-1e-12)).astype(np.int32)
    off=np.r_[0,np.cumsum(np.bincount(pair[:,0],minlength=len(nodes)))].astype(np.int32)
    return nodes,off,np.ascontiguousarray(pair[:,1],dtype=np.int32),dur

def expand(nodes,ids,times,stride,cfg):
    result=[nodes[ids[0]:ids[0]+1]]
    for i,j,t,u in zip(ids[:-1],ids[1:],times[:-1],times[1:]):
        a,b=nodes[i],nodes[j];L=np.linalg.norm(b-a);n=int(u-t)*stride
        if L<1e-12:
            result.append(np.repeat(a[None,:],n,axis=0));continue
        v=min(cfg.v_max,math.sqrt(L*cfg.a_max));tr=v/cfg.a_max;cr=max(0.,(L-v*v/cfg.a_max)/v);T=2*tr+cr
        tt=np.linspace(0,T,n+1)[1:];s=np.where(tt<tr,.5*cfg.a_max*tt*tt,np.where(tt<=tr+cr,.5*cfg.a_max*tr*tr+v*(tt-tr),L-.5*cfg.a_max*(T-tt)**2))
        pp=a+(s/L)[:,None]*(b-a);pp[-1]=b;result.append(pp)
    return np.ascontiguousarray(np.concatenate(result))

def pad(paths):
    H=max(map(len,paths))
    return np.stack([p[np.minimum(np.arange(H),len(p)-1)] for p in paths])

def plan_one(graph,i,n,cap,stride,paths,cfg,deadline):
    shape=(cap+1,)
    ids=np.zeros(shape,np.int32);ts=ids.copy();stats=np.zeros(4,np.int64)
    res=pad(paths) if paths else np.empty((0,1,2),float)
    budget=max(0,int((deadline-time.perf_counter())*1000))
    if budget<=0:return None,stats,-2,np.zeros(len(paths),np.int32)
    blockers=np.zeros(len(paths),np.int32)
    size=lib.roadmap_plan(graph[0],len(graph[0]),*graph[1:],i,n+i,cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,res,len(res),res.shape[1],budget,ids,ts,stats,blockers)
    return (expand(graph[0],ids[:size],ts[:size],stride,cfg) if size>0 else None),stats,size,blockers

def run(file,seed=0,spacing=.75,bin_s=.25,budget=5.,fixed=None,order_mode='distance'):
    t0=time.perf_counter();deadline=t0+budget
    d=load_instance(file);env=environment_from_instance(d);s,g=d['starts'],d['goals'];n=len(s)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(bin_s/cfg.dt);bin_s=stride*cfg.dt
    result=dict(instance=file.stem,seed=seed,mode='roadmap_repair_relaxed' if fixed is None else 'roadmap_repair_fixed',spacing=spacing,bin_s=bin_s,order_mode=order_mode,status='failed')
    graph=build(env,s,g,cfg,bin_s,spacing);result['graph_s']=time.perf_counter()-t0;result['nodes']=len(graph[0]);result['edges']=len(graph[2])
    # Relaxed common horizon derived from map size, independent of outcomes.
    H=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    caps=np.full(n,H,dtype=int) if fixed is None else np.floor(fixed/bin_s+1e-9).astype(int)
    result['max_horizon_s']=float(max(caps)*bin_s)
    rng=np.random.default_rng(seed)
    if order_mode=='bottleneck':
        # Tight starts should leave early; tight goals should be occupied late.
        deg=np.array([np.sum(graph[2][graph[1][i]:graph[1][i+1]]>=2*n) for i in range(2*n)])
        score=np.log1p(deg[n:])-np.log1p(deg[:n])
        order=np.lexsort((-np.linalg.norm(s-g,axis=1),-score))
    else: order=np.argsort(-np.linalg.norm(s-g,axis=1))
    maxdone=0;attempt=0;total=np.zeros(4,np.int64);failures=[]
    search_cut=deadline-.85
    routes={};ordered=[];reused=0;seen=set();budgeted_attempts=0
    while time.perf_counter()<search_cut-.015:
        attempt+=1
        # Keep the conflict-free prefix; replan only the suffix affected by
        # a priority move. Select likely blockers from exact collision votes.
        for j in range(len(ordered),n):
            i=int(order[j])
            p,st,code,votes=plan_one(graph,i,n,int(caps[i]),stride,ordered,cfg,min(search_cut,time.perf_counter()+.40))
            total+=st
            if p is None:
                failures.append((int(i),int(code),len(routes)));break
            routes[i]=p;ordered.append(p)
        budgeted_attempts+=1
        maxdone=max(maxdone,len(routes))
        if len(routes)==n:
            p=pad([routes[i] for i in range(n)]);result['search_s']=time.perf_counter()-t0-result['graph_s']
            tval=time.perf_counter(); check=validate_trajectory(p,s,g,env,cfg);result.update(check);result["independent_validation_s"]=time.perf_counter()-tval
            tfcl=time.perf_counter()
            try: ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
            except TimeoutError: ok=False;result['validation_timeout']=True
            result["fcl_validation_s"]=time.perf_counter()-tfcl
            elapsed=time.perf_counter()-t0;good=bool(ok and check['geometry_ok'] and check['endpoint_ok'] and check['kinematic_ok'] and elapsed<=budget)
            result.update(fcl_ok=bool(ok),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,g,cfg.dt),soc_m=sum_of_costs(p))
            if good:
                np.savez_compressed(here/f'{file.stem}_roadmap_v3_{order_mode}_{seed}_{"fixed" if fixed is not None else "relaxed"}.npz',paths=p,instance_hash=d['instance_hash'],dt=cfg.dt)
            break
        else:
            j=len(ordered)
            if j==0 and code==-1:
                result["static_cap_infeasible_for_at_least_one_agent"]=True;break
            if j and len(votes) and np.max(votes)>0:
                # Relocate failed agent before one likely blocker; prefer
                # later blockers occasionally to avoid rebuilding full prefix.
                eligible=np.flatnonzero(votes>0)
                top=eligible[np.argsort(-votes[eligible])[:min(3,len(eligible))]]
                k=int(top[0] if attempt%3 else rng.choice(top))
            elif j:
                k=max(0,j-3)
            else:
                k=0
            new=np.r_[order[:k],order[j],order[k:j],order[j+1:]] if j else rng.permutation(n)
            key=tuple(new.tolist())
            if key in seen or attempt%7==0:
                new=rng.permutation(n);k=0
            seen.add(tuple(new.tolist()))
            order=new
            reused+=k
            ordered=ordered[:k]
            routes={int(i):p for i,p in zip(order[:k],ordered)}
    result.update(attempts=attempt,reused_prefix_agents=reused,max_agents_planned=maxdone,stats=total.tolist(),failures=failures[:30],total_failures=len(failures),elapsed_s=time.perf_counter()-t0 if result['status']!='success' else elapsed)
    return result
if __name__=='__main__':
    for f in sys.argv[1:]:
        if f.startswith('--'):continue
        print(json.dumps(run(pathlib.Path(f),order_mode='bottleneck' if '--bottleneck' in sys.argv else 'distance')),flush=True)
