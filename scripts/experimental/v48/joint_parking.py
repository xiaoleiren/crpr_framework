"""Temporary berth selection. Each candidate must admit a final approach
in the graph with all *other* terminal discs held stationary. This is a
necessary geometric screen for late docking, not a global feasibility proof.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def joint_parking_targets(graph,s,g,gates,cfg,cut,seed=0):
    xy,off,nb,du=graph;n=len(s);src=np.repeat(np.arange(len(xy)),np.diff(off))
    a,b=xy[src],xy[nb];v=b-a;vv=np.sum(v*v,axis=1)
    out=np.arange(n,2*n,dtype=np.int32);chosen=[];info=[]
    diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-7
    # Only actual cut-heavy terminal blockers. Randomization affects
    # tie-breaking in candidate berth selection, never safety.
    demand=cut[n:].sum(1);rng=np.random.default_rng(seed)
    movable=demand>=max(3,n*.1)
    for i in sorted(np.flatnonzero(demand>=max(3,n*.1)),key=lambda i:-demand[i]):
        others=g[~movable]  # other certified bottleneck goals are not yet permanently occupied
        # Edge clearance against all other fixed final goal discs.
        ok=np.ones(len(src),bool)
        for p in others:
            z=p-a;f=np.clip(np.sum(z*v,axis=1)/np.maximum(vv,1e-30),0,1)
            ok &= np.sum((z-f[:,None]*v)**2,axis=1)>=diam**2
        M=csr_matrix((du[ok],(src[ok],nb[ok])),shape=(len(xy),len(xy)))
        dist=dijkstra(M,indices=n+i,directed=False)
        safe=np.arange(len(xy))>=2*n
        safe &= np.isfinite(dist)
        safe &= np.min(np.linalg.norm(xy[:,None]-g[None],axis=2),axis=1)>=diam+.04
        for j in chosen:safe &= np.linalg.norm(xy-xy[j],axis=1)>=diam+.12
        for q,l,h,yl,yh in gates:
            # Keep parked discs clear of the portal and its approach axis.
            safe &= ~((xy[:,q]>=l-1.1)&(xy[:,q]<=h+1.1)&(xy[:,1-q]>=yl-.75)&(xy[:,1-q]<=yh+.75))
        ix=np.flatnonzero(safe & (dist<=30))
        if not len(ix):
            info.append(dict(agent=int(i),cut_load=int(demand[i]),status='no_joint_berth'));continue
        # Prefer short direct docking and lower proximity to other goals.
        # Penalize needing an extra cross-wall event during late docking.
        score=dist[ix]+.5*np.linalg.norm(xy[ix]-s[i],axis=1)+rng.random(len(ix))*.15
        for q,l,h,yl,yh in gates:
            x=(l+h)/2;score+=7*((xy[ix,q]<x)!=(g[i,q]<x))
        j=int(ix[np.argmin(score)]);chosen.append(j);out[i]=j
        info.append(dict(agent=int(i),cut_load=int(demand[i]),berth_node=j,berth=xy[j].tolist(),final_docking_lb_bins=float(dist[j]),status='assigned_joint_docking'))
    return out,info
