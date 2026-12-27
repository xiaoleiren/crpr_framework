"""Persistent per-owner stationary-node wait masks; moving edges unchanged."""
import ctypes,pathlib,itertools,time,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from light_support import Route,expand
from express_solver import native as old
native=ctypes.CDLL(str(HERE/'cached_kernel.so'))
native.cached_plan.argtypes=old.resource_plan.argtypes+[np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS'),ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')]
native.cached_plan.restype=ctypes.c_int
native.clear_waitcache.argtypes=[]
native.clear_waitcache.restype=None
class WaitCache:
    def __init__(self,cfg,stride,cap,enabled=True):
        self.cfg=cfg;self.stride=stride;self.cap=cap;self.enabled=enabled
        self.tokens={};self.next=itertools.count(1);self.stats=np.zeros(2,np.int64)
        native.clear_waitcache()
    def token(self,graph,q):
        # exact graph object and canonical rest-to-rest primitives; graph and
        # arrays held by the solver for its lifetime. No pointer-address reuse.
        key=(id(graph[0]),q.ids.tobytes(),q.ticks.tobytes())
        if key not in self.tokens:self.tokens[key]=next(self.next)
        return self.tokens[key]
    def plan(self,graph,i,n,fixed,deadline,lo=None,hi=None):
        cfg=self.cfg;cap=self.cap;stride=self.stride
        ids=np.zeros(cap+1,np.int32);ts=ids.copy();stats=np.zeros(5,np.int64)
        paths=[p.samples for p in fixed.values()];Ptr=ctypes.POINTER(ctypes.c_double)
        res=(Ptr*len(paths))(*(p.ctypes.data_as(Ptr) for p in paths))
        lengths=np.array([len(p) for p in paths],np.int32);expires=np.full(len(paths),2**31-1,np.int32)
        votes=np.zeros(len(paths),np.int32);z=np.zeros(1,np.int32);st=np.zeros(2,np.int64)
        tokens=np.array([self.token(graph,p) for p in fixed.values()],np.uint64)
        if lo is None:lo=np.zeros(len(graph[2]),np.int32);hi=np.full(len(graph[2]),cap,np.int32)
        budget=int((deadline-time.perf_counter())*1000)
        if budget<=0:return None,stats,-2,votes
        rc=native.cached_plan(graph[0],len(graph[0]),*graph[1:],i,i+n,cap,stride,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,
           res,len(paths),lengths,budget,ids,ts,stats,votes,expires,0,1,z,z,z,0,lo,hi,tokens,int(self.enabled),st)
        self.stats+=st
        if rc<=0:return None,stats,int(rc),votes
        ids=ids[:rc].copy();ts=ts[:rc].copy()
        return Route(ids,ts,expand(graph[0],ids,ts,stride,cfg)),stats,int(rc),votes
