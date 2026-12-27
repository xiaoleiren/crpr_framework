"""Exact route-conflict evaluator shared by V44 full-assignment repair."""
import argparse, hashlib, itertools
from solver import *
from roadmap_probe import _load_config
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

