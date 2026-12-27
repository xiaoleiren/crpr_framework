"""Latest-departure route under the same fixed reservation trajectories.
Time reversal uses the original motion horizon; no endpoints are exchanged
in the final output and stationary tails are handled explicitly."""
import numpy as np,time
from schedule_solver import Route,expand,native_plan
def reverse_graph(graph,n):
    xy,off,nb,du=graph;perm=np.r_[np.arange(n,2*n),np.arange(n),np.arange(2*n,len(xy))].astype(np.int32)
    src=np.repeat(np.arange(len(xy)),np.diff(off));a=perm[src];b=perm[nb];z=np.lexsort((b,a))
    return (np.ascontiguousarray(xy[perm]),np.r_[0,np.cumsum(np.bincount(a,minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(b[z],dtype=np.int32),np.ascontiguousarray(du[z],dtype=np.int32)),perm
def reverse_plan(graph,rgraph,perm,i,n,cap,stride,fixed,cfg,deadline):
    rev={}
    for j,q in fixed.items():
        # Forward tail to common physical cap, then reverse it.
        ids=np.r_[q.ids,q.ids[-1]] if q.ticks[-1]<cap else q.ids
        tt=np.r_[q.ticks,cap] if q.ticks[-1]<cap else q.ticks
        ri=perm[ids[::-1]];rt=cap-tt[::-1]
        rev[j]=Route(ri.astype(np.int32),rt.astype(np.int32),expand(rgraph[0],ri,rt,stride,cfg))
    p,st,rc,votes=native_plan(rgraph,i,n,cap,stride,rev,cfg,deadline,sipp=True)
    if p is None:return None,st,rc,votes
    ids=perm[p.ids[::-1]];tt=cap-p.ticks[::-1]
    if tt[0]>0:ids=np.r_[ids[0],ids];tt=np.r_[0,tt]
    # Remove terminal waits: verifier reconstructs the implicit tail.
    while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];tt=tt[:-1]
    return Route(ids.astype(np.int32),tt.astype(np.int32),expand(graph[0],ids,tt,stride,cfg)),st,rc,votes
