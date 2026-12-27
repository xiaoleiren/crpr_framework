"""Diagnostic strict motion planning on a continuous visibility roadmap.
Native time-expanded search, not CR-PR or CCBS. All final output checks
are the unmodified V41 FCL and independent validator.
"""
from __future__ import annotations
import ctypes,pathlib,sys,time,json,math
import numpy as np
from scipy.spatial import cKDTree
from src.geometry import Circle,compute_makespan
from src.validation import _reference_distances,validate_trajectory
from src.instances import load_instance,environment_from_instance
from src.fcl_backend import FCLOracle
from src.objective import sum_of_costs
from src.config import CRPRConfig
import yaml
def _load_config(path):
    with open(path) as f:return yaml.safe_load(f)
here=pathlib.Path(__file__).parent
lib=ctypes.CDLL(str(here/'kernel.so'))
fp=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
lp=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
lib.roadmap_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),ctypes.c_int,ip,ctypes.c_int,ip,ip,lp,ip,ip,ctypes.c_int,ctypes.c_int,ip,ip,ip,ctypes.c_int,ip,ctypes.c_int]
lib.roadmap_plan.restype=ctypes.c_int

def clearance(a,b,env,r):
    good=np.ones(len(a),bool)
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    for o in env.obstacles:
        ix=np.flatnonzero(good&np.all(hi>=np.array([o.xmin-r,o.ymin-r]),axis=1)&np.all(lo<=np.array([o.xmax+r,o.ymax+r]),axis=1))
        if len(ix):
            good[ix]=_reference_distances(a[ix],b[ix],o)>=r-1e-12
    return good

def build(env,s,g,cfg,bin_s,spacing=.75):
    r=cfg.r_agent
    xs=np.arange(r,env.width-r+1e-9,spacing);ys=np.arange(r,env.height-r+1e-9,spacing)
    grid=np.stack(np.meshgrid(xs,ys,indexing='xy'),axis=-1).reshape(-1,2)
    grid=grid[clearance(grid,grid,env,r)]
    nodes=np.ascontiguousarray(np.concatenate([s,g,grid]))
    tree=cKDTree(nodes)
    pairs=tree.query_pairs(spacing*3.05,output_type='ndarray')
    # Long direct start-goal edges only if geometrically valid.
    pairs=np.concatenate((pairs,np.stack((np.arange(len(s)),np.arange(len(s))+len(s)),axis=1)))
    pairs=np.unique(pairs,axis=0)
    pairs=pairs[clearance(nodes[pairs[:,0]],nodes[pairs[:,1]],env,r)]
    pair=np.concatenate((pairs,pairs[:,::-1]));pair=pair[np.lexsort((pair[:,1],pair[:,0]))]
    length=np.linalg.norm(nodes[pair[:,0]]-nodes[pair[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(length*cfg.a_max));tr=v/cfg.a_max
    T=2*tr+np.divide(np.maximum(0,length-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    dur=np.maximum(1,np.ceil(T/bin_s-1e-12)).astype(np.int32)
    off=np.r_[0,np.cumsum(np.bincount(pair[:,0],minlength=len(nodes)))].astype(np.int32)
    return nodes,off,np.ascontiguousarray(pair[:,1],dtype=np.int32),dur

def expand(nodes,ids,times,stride,cfg):
    result=[nodes[ids[0]:ids[0]+1]]
    for i,j,t,u in zip(ids[:-1],ids[1:],times[:-1],times[1:]):
        a,b=nodes[i],nodes[j];L=np.linalg.norm(b-a);n=int(u-t)*stride
        if L<1e-12:
            result.append(np.repeat(a[None,:],n,axis=0));continue
        v=min(cfg.v_max,math.sqrt(L*cfg.a_max));tr=v/cfg.a_max;cr=max(0.,(L-v*v/cfg.a_max)/v);T=2*tr+cr
        tt=np.linspace(0,T,n+1)[1:];s=np.where(tt<tr,.5*cfg.a_max*tt*tt,np.where(tt<=tr+cr,.5*cfg.a_max*tr*tr+v*(tt-tr),L-.5*cfg.a_max*(T-tt)**2))
        pp=a+(s/L)[:,None]*(b-a);pp[-1]=b;result.append(pp)
    return np.ascontiguousarray(np.concatenate(result))

def pad(paths):
    H=max(map(len,paths))
    return np.stack([p[np.minimum(np.arange(H),len(p)-1)] for p in paths])

