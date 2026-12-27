"""Bounded conflict-based search inside a transactional fragment neighborhood.
Exact finite primitive-departure constraints, including unit waits. A conflict
witness partitions choices: at least one of those exact actions must change.
Outside commitments remain hard, and no UNKNOWN is interpreted as UNSAT."""
from pathlib import Path
import sys,ctypes,time,heapq,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
from fragments import piece, fast_clash
from roadmap_probe import fp,ip,lp
from fragments import native as original
Ptr=ctypes.POINTER(ctypes.c_double)
native=ctypes.CDLL(str(HERE/'constrained_kernel.so'))
native.constrained_plan.argtypes=list(original.fragment_plan.argtypes)+[ip,ctypes.c_int]
native.constrained_plan.restype=ctypes.c_int

def constrained(graph,task,allowed,book,cfg,stride,deadline,bans=(),back=False):
    paths=[];starts=[];ends=[];keys=[]
    for key,p in book.items():
        if p.owner==task.owner:continue
        lo=max(p.begin,task.begin);hi=min(p.end,task.end)
        if lo>hi:continue
        q=p.samples[(lo-p.begin)*stride:(hi-p.begin)*stride+1]
        if back:q=np.ascontiguousarray(q[::-1]);l=task.end-hi;h=task.end-lo
        else:l=lo-task.begin;h=hi-task.begin
        paths.append(q);starts.append(l);ends.append(h);keys.append(key)
    cap=task.end-task.begin
    ids=np.zeros(cap+1,np.int32);ticks=ids.copy();st=np.zeros(5,np.int64);votes=np.zeros(len(paths),np.int32)
    ptr=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
    begins=np.array(starts,np.int32);ends=np.array(ends,np.int32)
    aa=[]
    for u,v,t,du in bans:
        aa.append((v,u,task.end-t-du) if back else (u,v,t-task.begin))
    aa=np.asarray(aa,dtype=np.int32).reshape(-1).copy()
    budget=int((deadline-time.perf_counter())*1000)
    if budget<1:return None,-2
    start,goal=(task.goal,task.start) if back else (task.start,task.goal)
    rc=native.constrained_plan(graph[0],len(graph[0]),*graph[1:],allowed,start,goal,cap,stride,
           cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,ptr,len(paths),begins,ends,budget,0,ids,ticks,st,votes,aa,len(aa)//3)
    if rc<=0:return None,int(rc)
    ids=ids[:rc].copy();ticks=ticks[:rc].copy()
    if back:ids=ids[::-1].copy();ticks=task.end-ticks[::-1]
    else:ticks=ticks+task.begin
    return piece(task.owner,graph[0],ids,ticks,stride,cfg),int(rc)

def first_hit(a,b,stride,cfg):
    """Return absolute fine-sample segment start; a point at a shared
    endpoint is represented by that endpoint. Matches V53 predicate."""
    if a.owner==b.owner:return None
    l=max(a.begin,b.begin);h=min(a.end,b.end)
    if l>h:return None
    x=a.samples[(l-a.begin)*stride:(h-a.begin)*stride+1]-b.samples[(l-b.begin)*stride:(h-b.begin)*stride+1]
    rr=(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9)**2
    if len(x)==1:return l*stride if np.dot(x[0],x[0])<=rr else None
    v=np.diff(x,axis=0);vv=np.sum(v*v,axis=1)
    t=np.clip(np.divide(-np.sum(x[:-1]*v,axis=1),vv,out=np.zeros(len(v)),where=vv>0),0,1)
    ix=np.flatnonzero(np.sum((x[:-1]+t[:,None]*v)**2,axis=1)<=rr)
    return l*stride+int(ix[0]) if len(ix) else None

def action(p,sample,stride):
    if len(p.ticks)==1:return None
    t=sample//stride
    j=min(len(p.ticks)-2,int(np.searchsorted(p.ticks,t,side='right'))-1)
    u,v=int(p.ids[j]),int(p.ids[j+1]);a,b=int(p.ticks[j]),int(p.ticks[j+1])
    return (u,u,min(t,b-1),1) if u==v else (u,v,a,b-a)

def joint(graph,tasks,masks,book,cfg,stride,deadline,initial=None,node_limit=100):
    """Return (candidate, info). Exhausted is a proof only under fixed book,
    task anchors, graph and time grid. Node/time caps return UNKNOWN."""
    T={t.key:t for t in tasks};Q={};calls=0;expanded=0;unknown=0
    def solve(k,bans):
        nonlocal calls,unknown
        calls+=1;t=T[k]
        q,rc=constrained(graph,t,masks[t.region],book,cfg,stride,deadline,bans,t.kind in ('approach','transfer'))
        if rc==-2:unknown+=1
        return q,rc
    for k in T:
        p=(initial or {}).get(k)
        if p is not None and not any(fast_clash(p,q,stride,cfg) for q in book.values()):Q[k]=p;continue
        p,rc=solve(k,())
        if p is None:return None,dict(status='UNKNOWN' if rc==-2 else 'INFEASIBLE',expanded=expanded,calls=calls,unknown=unknown)
        Q[k]=p
    def conflicts(Q):
        return [(a,b) for a,b in itertools.combinations(Q,2) if fast_clash(Q[a],Q[b],stride,cfg)]
    def sig(bans):return tuple((k,tuple(sorted(v))) for k,v in sorted(bans.items()) if v)
    counter=itertools.count();root={k:frozenset() for k in T};seen={sig(root)};heap=[]
    def push(Q,bans):
        edges=conflicts(Q);heapq.heappush(heap,(len(edges),sum(map(len,bans.values())),next(counter),Q,bans,edges))
    push(Q,root)
    while heap and expanded<node_limit and time.perf_counter()<deadline:
        _,_,_,Q,bans,edges=heapq.heappop(heap);expanded+=1
        if not edges:return Q,dict(status='FEASIBLE',expanded=expanded,calls=calls,unknown=unknown)
        a,b=edges[0];hit=first_hit(Q[a],Q[b],stride,cfg)
        if hit is None:raise RuntimeError('inconsistent clash witness')
        for k in (a,b):
            ban=action(Q[k],hit,stride)
            if ban is None:continue # zero duration fixed point cannot change
            nb={**bans,k:bans[k]|{ban}};key=sig(nb)
            if key in seen:continue
            seen.add(key);p,rc=solve(k,nb[k])
            if p is not None:push({**Q,k:p},nb)
            if time.perf_counter()>=deadline:break
    status='INFEASIBLE' if not heap and not unknown and time.perf_counter()<deadline else 'UNKNOWN'
    return None,dict(status=status,expanded=expanded,calls=calls,unknown=unknown)
