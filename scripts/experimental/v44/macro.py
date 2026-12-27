"""Exact geometric macro-step engine wrapper and prefix construction."""
from solver import *
macro_lib=ctypes.CDLL(str(pathlib.Path(__file__).parent/'libmacro.so'))
macro_lib.macro_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ip,lp]
macro_lib.macro_plan.restype=ctypes.c_int
def prefix(graph,n,stride,slot,rounds,cfg,seed,budget):
    states=np.empty((rounds+1,n),np.int32);stats=np.zeros(4,np.int64)
    k=macro_lib.macro_plan(graph[0],len(graph[0]),*graph[1:],n,stride,slot,rounds,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,seed,int(budget*1000),states.ravel(),stats)
    if k<0:return np.arange(n,dtype=np.int32)[None,:],stats.tolist(),int(k)
    return states[:k+1].copy(),stats.tolist(),int(k)
