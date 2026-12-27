"""Absolute-time active pieces and a compositional boundary oracle.
Unplanned fragments are not committed complete routes.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from light_support import Route,expand
from roadmap_probe import fp,ip,lp
native=ctypes.CDLL(str(HERE/'fragment_kernel.so'))
Ptr=ctypes.POINTER(ctypes.c_double)
native.fragment_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,
    np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS'),
    *([ctypes.c_int]*4),*([ctypes.c_double]*4),ctypes.POINTER(Ptr),ctypes.c_int,ip,ip,ctypes.c_int,ctypes.c_int,ip,ip,lp,ip]
native.fragment_plan.restype=ctypes.c_int

@dataclass(frozen=True)
class Task:
    key:tuple
    owner:int
    start:int
    goal:int
    begin:int
    end:int
    region:int
    kind:str
@dataclass(frozen=True)
class Piece:
    owner:int
    ids:np.ndarray
    ticks:np.ndarray
    samples:np.ndarray
    @property
    def begin(self):return int(self.ticks[0])
    @property
    def end(self):return int(self.ticks[-1])

def piece(owner,xy,ids,ticks,stride,cfg):
    ids=np.asarray(ids,np.int32);ticks=np.asarray(ticks,np.int32)
    assert len(ids)==len(ticks) and np.all(np.diff(ticks)>0)
    samples=expand(xy,ids,ticks-ticks[0],stride,cfg) if len(ids)>1 else np.ascontiguousarray(xy[ids])
    return Piece(owner,ids,ticks,samples)

def clash(a,b,stride,cfg):
    if a.owner==b.owner:return False
    l=max(a.begin,b.begin);h=min(a.end,b.end)
    if l>h:return False
    x=a.samples[(l-a.begin)*stride:(h-a.begin)*stride+1]-b.samples[(l-b.begin)*stride:(h-b.begin)*stride+1]
    rr=(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9)**2
    if len(x)==1:return bool(np.dot(x[0],x[0])<=rr)
    v=np.diff(x,axis=0);vv=np.sum(v*v,axis=1)
    t=np.clip(np.divide(-np.sum(x[:-1]*v,axis=1),vv,out=np.zeros(len(v)),where=vv>0),0,1)
    return bool(np.any(np.sum((x[:-1]+t[:,None]*v)**2,axis=1)<=rr))

def plan(graph,task,allowed,book,cfg,stride,deadline,back=False):
    paths=[];starts=[];ends=[];keys=[]
    for key,p in book.items():
        if p.owner==task.owner:continue
        lo=max(p.begin,task.begin);hi=min(p.end,task.end)
        if lo>hi:continue
        q=p.samples[(lo-p.begin)*stride:(hi-p.begin)*stride+1]
        if back:
            q=np.ascontiguousarray(q[::-1]);l=task.end-hi;h=task.end-lo
        else:l=lo-task.begin;h=hi-task.begin
        paths.append(q);starts.append(l);ends.append(h);keys.append(key)
    cap=task.end-task.begin
    ids=np.zeros(cap+1,np.int32);ticks=ids.copy();st=np.zeros(5,np.int64);votes=np.zeros(len(paths),np.int32)
    ptr=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
    begins=np.array(starts,np.int32);ends=np.array(ends,np.int32)
    budget=int((deadline-time.perf_counter())*1000)
    if budget<1:return None,-2,st,{}
    start,goal=(task.goal,task.start) if back else (task.start,task.goal)
    rc=native.fragment_plan(graph[0],len(graph[0]),*graph[1:],allowed,start,goal,cap,stride,
           cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,ptr,len(paths),begins,ends,budget,0,ids,ticks,st,votes)
    ranking={k:int(v) for k,v in zip(keys,votes) if v}
    if rc<=0:return None,int(rc),st,ranking
    ids=ids[:rc].copy();ticks=ticks[:rc].copy()
    if back:ids=ids[::-1].copy();ticks=task.end-ticks[::-1]
    else:ticks=ticks+task.begin
    return piece(task.owner,graph[0],ids,ticks,stride,cfg),int(rc),st,ranking

def assemble(n,tasks,transits,committed,graph,cfg,stride,cap):
    routes={}
    for i in range(n):
        tt=[z for z in tasks if z.owner==i]
        if any(z.key not in committed for z in tt):continue
        seq=sorted([committed[z.key] for z in tt]+[p for p in transits.values() if p.owner==i],key=lambda p:(p.begin,p.end))
        ids=[];ticks=[]
        for p in seq:
            if ids:
                if ids[-1]!=p.ids[0] or ticks[-1]!=p.ticks[0]:raise ValueError('fragment seam mismatch')
                ids.extend(p.ids[1:]);ticks.extend(p.ticks[1:])
            else:ids.extend(p.ids);ticks.extend(p.ticks)
        if not ids or ticks[0]!=0 or ticks[-1]!=cap or ids[0]!=i or ids[-1]!=n+i:raise ValueError('incomplete trajectory')
        ids=np.asarray(ids,np.int32);ticks=np.asarray(ticks,np.int32)
        # Trim final explicit hold to first final stopping time; original
        # validator preserves final occupancy via padding and holding.
        while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];ticks=ticks[:-1]
        routes[i]=Route(ids,ticks,expand(graph[0],ids,ticks,stride,cfg))
    return routes

native.active_clash.argtypes=[fp,fp,ctypes.c_int,ctypes.c_double]
native.active_clash.restype=ctypes.c_int
def fast_clash(a,b,stride,cfg):
    if a.owner==b.owner:return False
    l=max(a.begin,b.begin);h=min(a.end,b.end)
    if l>h:return False
    x=a.samples[(l-a.begin)*stride:(h-a.begin)*stride+1]
    y=b.samples[(l-b.begin)*stride:(h-b.begin)*stride+1]
    return bool(native.active_clash(x,y,len(x),2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9))
