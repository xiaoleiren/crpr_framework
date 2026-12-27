"""Sample-level conflict times of the actual conditional V53 fragments.
Graph connectedness is descriptive, not an independent decomposition proof."""
from pathlib import Path
import sys,time,argparse,json,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,decompose,schedule
from capacity_schedule import pressure,occupancy
from fragments import plan

def hit_ticks(a,b,stride,cfg):
    if a.owner==b.owner:return np.array([],int)
    l=max(a.begin,b.begin);h=min(a.end,b.end)
    if l>h:return np.array([],int)
    x=a.samples[(l-a.begin)*stride:(h-a.begin)*stride+1]-b.samples[(l-b.begin)*stride:(h-b.begin)*stride+1]
    rr=(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9)**2
    if len(x)==1:return np.array([l]) if np.dot(x[0],x[0])<=rr else np.array([],int)
    v=np.diff(x,axis=0);vv=np.sum(v*v,axis=1)
    t=np.clip(np.divide(-np.sum(x[:-1]*v,axis=1),vv,out=np.zeros(len(v)),where=vv>0),0,1)
    return np.unique(l+np.flatnonzero(np.sum((x[:-1]+t[:,None]*v)**2,axis=1)<=rr)//stride)

def biggest(edges):
    adj={}
    for a,b in edges:adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
    unseen=set(adj);best=0
    while unseen:
        q=[unseen.pop()];n=1
        while q:
            more=adj[q.pop()]&unseen;unseen-=more;q.extend(more);n+=len(more)
        best=max(best,n)
    return best

def inspect(file):
    d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order);m=model(d,g,cfg,stride,cap)
    ss=[schedule(m,n,cap,z,3,5,switch=8) for z in itertools.product((1,-1),repeat=len(m[0]))]
    valid=[s for s in ss if decompose(s,m,g,n,cap,stride,cfg)]
    if not valid:return
    bases=[min(valid,key=lambda s:s['last_event_tick']),min(valid,key=lambda s:pressure(s,m,n,cap))]
    for label,s in zip(('earliest','pressure'),bases):
        tasks,transits,anchors=decompose(s,m,g,n,cap,stride,cfg);T={t.key:t for t in tasks};paths={};failed=[];unknown=[]
        for t in tasks:
            q,rc,_,_=plan(g,t,m[5][t.region],{**transits,**anchors},cfg,stride,time.perf_counter()+.2,t.kind in ('approach','transfer'))
            if q is not None:paths[t.key]=q
            elif rc==-1:failed.append(t.key)
            else:unknown.append(t.key)
        edges={}
        for a,b in itertools.combinations(paths,2):
            h=hit_ticks(paths[a],paths[b],stride,cfg)
            if len(h):edges[a,b]=h
        r=dict(instance=Path(file).stem,mode=label,firsts=s['firsts'],hash=d['instance_hash'],failed=failed,unknown=unknown,peaks=occupancy(s,m,n,cap).max(1).tolist(),edges=len(edges),all_components=biggest(edges))
        for room in range(len(m[0])+1):
            e={(a,b):h for (a,b),h in edges.items() if T[a].region==room==T[b].region}
            r[f'room{room}']={'pieces':sum(t.region==room for t in tasks),'conditional_pieces':sum(T[k].region==room for k in paths),'global':biggest(e),'window5s':max((biggest([k for k,h in e.items() if np.any((h>=a)&(h<a+20))]) for a in range(cap-19)),default=0),'window10s':max((biggest([k for k,h in e.items() if np.any((h>=a)&(h<a+40))]) for a in range(cap-39)),default=0)}
        yield r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',required=True);x=a.parse_args()
    with open(x.out,'x') as f:
        for p in x.files:
            for r in inspect(p):f.write(json.dumps(r)+'\n');f.flush();print(r,flush=True)
