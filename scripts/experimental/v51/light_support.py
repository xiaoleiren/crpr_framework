"""Lightweight exact pair check and reverse cache. Same geometry and
time-reversal semantics as V49 Pool.conflict and V50 ReverseReservationCache;
does not import CP-SAT because V51 does not select columns."""
import sys,pathlib,ctypes,time
from collections import OrderedDict
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
for v in ('v48','v47','v44'):sys.path.insert(0,str(HERE.parent/v))
from solver import (Route, native_plan, enhanced_build, initial_order,
    terminal_cut_load, load_instance, environment_from_instance, CRPRConfig, _load_config, expand)
from express import express_graph
from event_solver import validate_save
from roadmap_probe import lib,fp
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int
class Pool:
    """Only the V49 pair test, with the same conservative predicate."""
    def __init__(self,n,cfg,stride):
        self.cfg=cfg;self.stride=stride;self.diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    def conflict(self,p,q):
        return bool(lib.route_conflict(p.samples,len(p.samples),q.samples,len(q.samples),self.diam,self.cfg.a_max,self.cfg.dt,self.stride))

def reverse_graph(graph,n):
    xy,off,nb,du=graph;perm=np.r_[np.arange(n,2*n),np.arange(n),np.arange(2*n,len(xy))].astype(np.int32)
    src=np.repeat(np.arange(len(xy)),np.diff(off));a=perm[src];b=perm[nb];z=np.lexsort((b,a))
    return (np.ascontiguousarray(xy[perm]),np.r_[0,np.cumsum(np.bincount(a,minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(b[z],dtype=np.int32),np.ascontiguousarray(du[z],dtype=np.int32)),perm

class ReverseReservationCache:
    def __init__(self,graph,rgraph,perm,cap,stride,cfg,capacity=256):
        self.graph=graph;self.rgraph=rgraph;self.perm=perm;self.cap=cap;self.stride=stride;self.cfg=cfg
        self.capacity=capacity;self.cache=OrderedDict();self.hits=0;self.misses=0;self.build_s=0.
    def fixed(self,q):
        key=id(q)
        if key in self.cache:
            original,rv=self.cache.pop(key);assert original is q
            self.cache[key]=(original,rv);self.hits+=1;return rv
        t=time.perf_counter();cap=self.cap;perm=self.perm
        ids=np.r_[q.ids,q.ids[-1]] if q.ticks[-1]<cap else q.ids
        tt=np.r_[q.ticks,cap] if q.ticks[-1]<cap else q.ticks
        ri=perm[ids[::-1]];rt=cap-tt[::-1]
        rv=Route(ri.astype(np.int32),rt.astype(np.int32),expand(self.rgraph[0],ri,rt,self.stride,self.cfg))
        self.cache[key]=(q,rv);self.misses+=1;self.build_s+=time.perf_counter()-t
        if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return rv
    def plan(self,i,n,fixed,deadline):
        rv={}
        for j,q in fixed.items():
            if time.perf_counter()>=deadline:return None,np.zeros(5,np.int64),-2,np.zeros(len(fixed),np.int32)
            rv[j]=self.fixed(q)
        p,st,rc,votes=native_plan(self.rgraph,i,n,self.cap,self.stride,rv,self.cfg,deadline,sipp=True)
        if p is None:return None,st,rc,votes
        ids=self.perm[p.ids[::-1]];tt=self.cap-p.ticks[::-1]
        if tt[0]>0:ids=np.r_[ids[0],ids];tt=np.r_[0,tt]
        while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];tt=tt[:-1]
        return Route(ids.astype(np.int32),tt.astype(np.int32),expand(self.graph[0],ids,tt,self.stride,self.cfg)),st,rc,votes
