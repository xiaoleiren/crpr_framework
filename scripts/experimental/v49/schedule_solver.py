"""V49 joint temporal resource search. Prototype; no benchmark claims."""
from __future__ import annotations
import sys,pathlib,time,math,json,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v48'))
from express import express_graph
sys.path.insert(0,str(HERE.parent/'v47'))
from event_solver import validate_save
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import Route,expand,CRPRConfig,_load_config,load_instance,environment_from_instance,native_plan
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from schedule_core import schedule
def shortest(graph,i,n,penalty=None):
    xy,off,nb,du=graph;src=np.repeat(np.arange(len(xy)),np.diff(off))
    legal=((src>=2*n)|(src==i)|(src==i+n))&((nb>=2*n)|(nb==i)|(nb==i+n))
    w=du if penalty is None else du+penalty[i]
    mat=csr_matrix((w[legal],(src[legal],nb[legal])),shape=(len(xy),len(xy)))
    _,pred=dijkstra(mat,indices=i,return_predecessors=True,directed=True)
    ids=[i+n]
    while ids[-1]!=i:
        j=int(pred[ids[-1]])
        if j<0:raise ValueError('static path missing')
        ids.append(j)
    return np.array(ids[::-1],np.int32)
def decode(ids,ticks):
    # each non-wait primitive departure, fixed minimum durations
    moving=np.flatnonzero(ids[1:]!=ids[:-1])
    return np.r_[ids[0],ids[moving+1]],ticks[moving]
def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,partial=None,lock=0,progress=None,avoid=0.,cores=False):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph,gates,macro=express_graph(env,s,g,cfg,bs);xy=graph[0]
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='joint_temporal',strict_success=False,status='failed',cap_ticks=cap,graph_s=time.perf_counter()-t0,partial_seed=bool(partial))
    penalty=None
    if avoid:
        src=np.repeat(np.arange(len(xy)),np.diff(graph[1]));a=xy[src];b=xy[graph[2]];v=b-a
        w=xy[None,:2*n]-a[:,None];vv=np.sum(v*v,axis=1)
        u=np.clip(np.divide(np.sum(w*v[:,None,:],axis=2),vv[:,None],out=np.zeros((len(a),2*n)),where=vv[:,None]>0),0,1)
        dist=np.linalg.norm(w-u[...,None]*v[:,None,:],axis=2);hit=np.maximum(0,1-dist/(2*cfg.r_agent+.04))
        hit=hit.reshape(len(a),2,n).sum(1);total=hit.sum(1)
        penalty=avoid*(total[None]-hit.T)
    paths=[shortest(graph,i,n,penalty) for i in range(n)];hints=[None]*n;owners=[];fixed=[];routes={}
    if partial:
        with np.load(partial) as p:
            assert str(p['instance_hash'])==str(d['instance_hash']) and np.array_equal(xy,p['nodes'])
            owners=p['owners'].tolist()
            for k,i in enumerate(owners):
                a,b=p['offsets'][k:k+2];ii,tt=p['ids'][a:b],p['ticks'][a:b]
                paths[i],hints[i]=decode(ii,tt);routes[i]=Route(ii,tt,expand(xy,ii,tt,stride,cfg))
        missing=sorted(set(range(n))-set(owners));r['seed_agents']=len(owners);r['missing']=missing
        if lock and missing:
            # select neighbors according to collision votes from the actual
            # reservation failure, not generic Euclidean distance.
            votes=np.zeros(len(owners))
            for i in missing:
                plan,st,rc,v=native_plan(graph,i,n,cap,stride,routes,cfg,min(deadline,time.perf_counter()+.12),sipp=True)
                votes+=v
                if plan is not None:paths[i],hints[i]=decode(plan.ids,plan.ticks)
            order=np.argsort(-votes,kind='stable');unlocked=set(owners[j] for j in order[:lock]);fixed=[i for i in owners if i not in unlocked]
            r['unlocked']=sorted(unlocked)
            for i in missing:
                plan,*_=native_plan(graph,i,n,cap,stride,{j:routes[j] for j in fixed},cfg,min(deadline,time.perf_counter()+.20),sipp=True)
                if plan is not None:paths[i],hints[i]=decode(plan.ids,plan.ticks)
    cutoff=deadline-(1.05 if n>=80 else .70)
    result,stats=schedule(xy,paths,hints,cfg,stride,cap,cutoff,expand,fixed,seed,cores)
    r.update(schedule=stats,elapsed_s=time.perf_counter()-t0)
    if progress:pathlib.Path(progress).write_text(json.dumps(r))
    if result is not None:
        routes={i:Route(ids,ts,expand(xy,ids,ts,stride,cfg)) for i,(ids,ts) in enumerate(result)}
        r['solution_ticks']=max(int(q.ticks[-1]) for q in routes.values())
        if r['solution_ticks']<=cap:validate_save(routes,graph,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--partial');a.add_argument('--lock',type=int,default=0);a.add_argument('--progress');a.add_argument('--avoid',type=float,default=0.);a.add_argument('--cores',action='store_true');x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.partial,x.lock,x.progress,x.avoid,x.cores)),flush=True)
