"""Memoize V49's exact reversed fixed reservation construction.
No time discretization, collision threshold, search state or horizon change.
Objects retained alongside id keys prevent reuse of stale object identities;
cache is bounded and scoped to a single immutable graph/config/horizon.
"""
from collections import OrderedDict
import time
import numpy as np
from reverse_time import Route,expand,native_plan

class ReverseReservationCache:
    def __init__(self, graph,rgraph,perm,cap,stride,cfg,capacity=256):
        self.graph=graph;self.rgraph=rgraph;self.perm=perm;self.cap=cap;self.stride=stride;self.cfg=cfg
        self.capacity=capacity;self.cache=OrderedDict();self.hits=0;self.misses=0;self.build_s=0.
    def fixed(self,q):
        key=id(q)
        if key in self.cache:
            original,rev=self.cache.pop(key);assert original is q
            self.cache[key]=(original,rev);self.hits+=1;return rev
        t=time.perf_counter();cap=self.cap;perm=self.perm
        ids=np.r_[q.ids,q.ids[-1]] if q.ticks[-1]<cap else q.ids
        tt=np.r_[q.ticks,cap] if q.ticks[-1]<cap else q.ticks
        ri=perm[ids[::-1]];rt=cap-tt[::-1]
        rev=Route(ri.astype(np.int32),rt.astype(np.int32),expand(self.rgraph[0],ri,rt,self.stride,self.cfg))
        self.cache[key]=(q,rev);self.misses+=1;self.build_s+=time.perf_counter()-t
        if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return rev
    def plan(self,i,n,fixed,deadline):
        rev={}
        for j,q in fixed.items():
            if time.perf_counter()>=deadline:return None,np.zeros(5,np.int64),-2,np.zeros(len(fixed),np.int32)
            rev[j]=self.fixed(q)
        p,st,rc,votes=native_plan(self.rgraph,i,n,self.cap,self.stride,rev,self.cfg,deadline,sipp=True)
        if p is None:return None,st,rc,votes
        ids=self.perm[p.ids[::-1]];tt=self.cap-p.ticks[::-1]
        if tt[0]>0:ids=np.r_[ids[0],ids];tt=np.r_[0,tt]
        while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];tt=tt[:-1]
        return Route(ids.astype(np.int32),tt.astype(np.int32),expand(self.graph[0],ids,tt,self.stride,self.cfg)),st,rc,votes
