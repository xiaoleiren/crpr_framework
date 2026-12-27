"""V43 experimental spatio-temporal reservation planner. No claim of completeness.
Full path primitives retained. No map/radius/horizon changes relative to V42.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from roadmap_probe import *
from graph import enhanced_build,terminal_cut_load
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scripts.run_benchmark import _load_config

@dataclass
class Route:
    ids: np.ndarray
    ticks: np.ndarray
    samples: np.ndarray

def native_plan(graph,i,n,cap,stride,routes,cfg,deadline,ghosts=None,guard=0,release=0,sipp=False):
    ids=np.zeros(cap+1,np.int32);ts=ids.copy();stats=np.zeros(4,np.int64)
    paths=[r.samples for r in routes.values()]
    expires=[2**31-1]*len(paths)
    if ghosts is not None and guard>0:
        paths.extend(np.ascontiguousarray(p[None,:]) for p in ghosts)
        expires.extend([guard*stride]*len(ghosts))
    # Zero-copy ragged reservation interface: numpy buffers kept alive through native call.
    lengths=np.array([len(p) for p in paths],np.int32)
    Pointer=ctypes.POINTER(ctypes.c_double)
    res=(Pointer*len(paths))(*(p.ctypes.data_as(Pointer) for p in paths))
    expires=np.array(expires,np.int32);votes=np.zeros(len(paths),np.int32)
    budget=max(0,int((deadline-time.perf_counter())*1000))
    if budget<=0:return None,stats,-2,votes
    size=lib.roadmap_plan(graph[0],len(graph[0]),*graph[1:],i,n+i,cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,res,len(paths),lengths,budget,ids,ts,stats,votes,expires,int(release),int(sipp))
    if size<=0:return None,stats,size,votes
    ids=ids[:size].copy();ts=ts[:size].copy()
    return Route(ids,ts,expand(graph[0],ids,ts,stride,cfg)),stats,size,votes

def static_traffic(graph,s,g,r):
    n=len(s);xy,off,nb,du=graph
    _,pred=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=np.arange(n),return_predecessors=True,directed=False)
    points=np.concatenate([s,g]);loads=np.zeros(2*n)
    for i in range(n):
        ids=[i+n]
        while ids[-1]!=i:
            j=int(pred[i,ids[-1]])
            if j<0:break
            ids.append(j)
        if ids[-1]!=i:continue
        a=xy[ids[:-1]];b=xy[ids[1:]];v=b-a
        w=points[:,None,:]-a[None]
        vv=np.sum(v*v,axis=1)
        t=np.clip(np.divide(np.sum(w*v,axis=2),vv,out=np.zeros((2*n,len(a))),where=vv>0),0,1)
        d=np.linalg.norm(w-t[...,None]*v,axis=2)
        hit=np.any(d<2*r+1e-9,axis=1);hit[[i,n+i]]=False
        loads+=hit
    return loads[:n],loads[n:]

def initial_order(graph,s,g,cfg,mode):
    n=len(s);d=np.linalg.norm(s-g,axis=1)
    deg=np.array([np.sum(graph[2][graph[1][i]:graph[1][i+1]]>=2*n) for i in range(2*n)])
    score=np.log1p(deg[n:])-np.log1p(deg[:n])
    if mode in ('traffic','cut','flow'):
        a,b=static_traffic(graph,s,g,cfg.r_agent)
        score+=np.log1p(a)-np.log1p(b)
    if mode in ('cut','flow'):
        cs,cg=terminal_cut_load(graph,s,g,cfg.r_agent)
        score+=2*(np.log1p(cs)-np.log1p(cg))
    if mode=='flow':
        # Prefer same-direction streams unless terminal cut score dominates.
        axis=int(np.argmax(graph[0].max(axis=0)-graph[0].min(axis=0)))
        score+=1.5*np.sign(g[:,axis]-s[:,axis])
    if mode=='distance':score=np.zeros(n)
    return np.lexsort((-d,-score)).tolist(),score

def strict_certificate(paths,cfg):
    # For each rest-to-rest primitive, the true centre stays on the spatial
    # segment and acceleration norm <= a_max. The error to a fine-grid chord
    # is <= a_max*dt^2/8 for each robot. Static clearance unaffected; pair
    # separation must exceed diameter + twice this error. Independent exact
    # relative line-segment minimum and conservative block filter.
    from src.time_broadphase import time_block_bounds,overlapping_blocks,block_segments
    r=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4
    lo,hi=time_block_bounds(paths)
    hits=0;minimum_margin=float('inf')
    for i in range(len(paths)):
        mask=overlapping_blocks(lo,hi,i,r+1e-9)
        for j in range(i+1,len(paths)):
            if not mask[j].any():continue
            ix=block_segments(mask[j],paths.shape[1]-1)
            q=paths[i,ix]-paths[j,ix];w=paths[i,ix+1]-paths[j,ix+1]-q
            ww=np.einsum('ij,ij->i',w,w)
            u=np.clip(np.divide(-np.einsum('ij,ij->i',q,w),ww,out=np.zeros_like(ww),where=ww>0),0,1)
            d=np.linalg.norm(q+u[:,None]*w,axis=1)
            m=float(d.min()-r);minimum_margin=min(minimum_margin,m)
            if m<1e-10:hits+=1
    return dict(continuous_pair_certificate=hits==0,certificate_bad_pairs=hits,relative_chord_inflation_m=cfg.a_max*cfg.dt**2/4,certificate_tested_min_margin_m=minimum_margin if np.isfinite(minimum_margin) else None)

def solve(file,seed=0,budget=5.,order_mode='traffic',reverse=False,guard=0,repair=True,release=0,output=None,graph_kind="standard",sipp=False,absolute_deadline=None,progress=None,coalition=False,cut_repair=False):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);orig_s,orig_g=d['starts'],d['goals'];s,g=(orig_g,orig_s) if reverse else (orig_s,orig_g);n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bin_s=cfg.dt*stride
    graph=enhanced_build(env,s,g,cfg,bin_s,.75,graph_kind)
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bin_s)
    rng=np.random.default_rng(seed);order,score=initial_order(graph,s,g,cfg,order_mode)
    cuts=terminal_cut_load(graph,s,g,cfg.r_agent,details=True)[n:] if cut_repair else None
    graph_s=time.perf_counter()-t0
    routes={};best={};stats=np.zeros(4,np.int64);attempts=repairs=accepts=0;replanned=0;fail=[];events=[]
    cutoff=deadline-(.90 if n>=80 else .65)
    def one(i,fixed,limit=.14,late=0):
        nonlocal stats,replanned
        keys=list(fixed)
        ghosts=s[[j for j in range(n) if j not in fixed and j!=i]] if guard else None
        p,st,code,votes=native_plan(graph,i,n,cap,stride,fixed,cfg,min(cutoff,time.perf_counter()+limit),ghosts,guard,late,sipp)
        stats+=st;replanned+=1
        return p,code,keys,votes[:len(keys)]
    stall=0;block_memory={}
    while order and time.perf_counter()<cutoff-.015:
        i=order.pop(0)
        if i in routes:continue
        attempts+=1
        p,code,keys,votes=one(i,routes)
        if p is not None:
            routes[i]=p
        else:
            fail.append((i,int(code),len(routes)))
            stall+=1
            block_memory[i]={a:int(v) for a,v in zip(keys,votes) if v>0}
            if repair and keys and time.perf_counter()<cutoff-.05:
                repairs+=1
                # Include best native blocker; rank other candidates by
                # conflict votes rather than indiscriminate full suffix.
                k=min(len(keys),2+(stall//3)%6)
                missing=[i]
                if coalition and stall>=3:
                    missing+= [a for a in order if a not in routes and a!=i][:min(3,1+stall//5)]
                    aggregate=np.array([sum(block_memory.get(a,{}).get(key,0) for a in missing) for key in keys])
                    votes=np.maximum(votes,aggregate)
                    k=min(len(keys),k+len(missing)-1)
                if cuts is not None:
                    # Promote terminal discs that individually disconnect a
                    # pending demand on the roadmap. The actual time planner
                    # still determines whether a collision-free route exists.
                    critical=np.array([sum(cuts[a,b] for b in missing) for a in keys])
                    votes=votes.astype(float)+critical*(float(votes.max(initial=0))+1)
                top=np.argsort(-votes)[:min(len(keys),max(k,2*k))]
                selected=rng.choice(top,size=k,replace=False)
                if np.max(votes)>0:selected[0]=int(np.argmax(votes));selected=np.unique(selected)
                rem=[keys[j] for j in selected]
                trial={a:p for a,p in routes.items() if a not in rem}
                seq=missing+sorted(rem,key=lambda a:-score[a])
                if repairs%4==0:rng.shuffle(seq)
                for j in seq:
                    if time.perf_counter()>=cutoff-.015:break
                    p,_,_,_=one(j,trial,late=release if j!=i else 0)
                    if p is not None:trial[j]=p
                accept=len(trial)>=len(routes) and (i in trial or len(trial)>len(routes))
                events.append(dict(agent=i,removed=rem,order=seq,before=len(routes),after=len(trial),accepted=accept))
                if accept:
                    routes=trial;accepts+=1
                    order=[a for a in order if a not in routes]
                    for a in rem:
                        if a not in routes and a not in order:order.append(a)
            if i not in routes and repair:order.append(i)
        if len(routes)>len(best):
            best=routes.copy();stall=0
            if progress:
                pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),attempts=attempts,elapsed_s=time.perf_counter()-t0)))
    result=dict(instance=file.stem,seed=seed,mode='v43_subset' if repair else 'v43_priority',reverse=reverse,guard_bins=guard,release_bins=release,
        order_mode=order_mode,graph_kind=graph_kind,sipp=sipp,coalition=coalition,cut_repair=cut_repair,instance_hash=d['instance_hash'],status='failed',graph_s=graph_s,search_s=time.perf_counter()-t0-graph_s,
        max_agents_planned=len(best),attempts=attempts,subset_repairs=repairs,subset_accepts=accepts,candidate_plans=replanned,stats=stats.tolist(),failures=fail,events=events)
    if len(best)==n:
        p=pad([best[i].samples for i in range(n)])
        if reverse:p=np.ascontiguousarray(p[:,::-1])
        tv=time.perf_counter();v=validate_trajectory(p,orig_s,orig_g,env,cfg);result.update(v);result['independent_validation_s']=time.perf_counter()-tv
        tf=time.perf_counter()
        try: fcl_ok,_=FCLOracle(env,cfg.r_agent,deadline).feasible(p)
        except TimeoutError:fcl_ok=False;result['validation_timeout']=True
        result['fcl_validation_s']=time.perf_counter()-tf
        tc=time.perf_counter();cert=strict_certificate(p,cfg);result.update(cert);result['continuous_certificate_s']=time.perf_counter()-tc
        elapsed=time.perf_counter()-t0;good=bool(fcl_ok and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate'] and time.perf_counter()<=deadline)
        result.update(fcl_ok=bool(fcl_ok),strict_success=good,status='success' if good else 'invalid_or_timeout',makespan_s=compute_makespan(p,orig_g,cfg.dt),soc_m=sum_of_costs(p))
        if output and good:
            # Lazy serialization outside solver-phase; external runner separately counts output time.
            off=np.r_[0,np.cumsum([len(best[i].ids) for i in range(n)])]
            np.savez(output,paths=p,instance_hash=d['instance_hash'],dt=cfg.dt,nodes=graph[0],primitive_offsets=off,
                primitive_nodes=np.concatenate([best[i].ids for i in range(n)]),primitive_ticks=np.concatenate([best[i].ticks for i in range(n)]),
                stride=stride,reverse=reverse)
    else:elapsed=time.perf_counter()-t0
    result['elapsed_s']=elapsed
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file',type=pathlib.Path);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--budget',type=float,default=5.)
    ap.add_argument('--order',choices=['traffic','bottleneck','distance','cut','flow'],default='traffic');ap.add_argument('--reverse',action='store_true');ap.add_argument('--guard',type=int,default=0);ap.add_argument('--release',type=int,default=0);ap.add_argument('--priority-only',action='store_true');ap.add_argument('--sipp',action='store_true');ap.add_argument('--coalition',action='store_true');ap.add_argument('--cut-repair',action='store_true');ap.add_argument('--absolute-deadline',type=float);ap.add_argument('--progress');ap.add_argument('--output');ap.add_argument('--graph',choices=['standard','long','detour','both'],default='standard')
    a=ap.parse_args();print(json.dumps(solve(a.file,a.seed,a.budget,a.order,a.reverse,a.guard,not a.priority_only,a.release,a.output,a.graph,a.sipp,a.absolute_deadline,a.progress,a.coalition,a.cut_repair)),flush=True)
