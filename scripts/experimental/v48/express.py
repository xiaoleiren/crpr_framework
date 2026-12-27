"""Long visibility primitives targeted at portal entrances and exits.
Unlike uniform graph densification, only original terminals and the
existing safe centerline approach berths receive long connections.
"""
from resources import graph_with_transit, clearance
import numpy as np

def express_graph(env,s,g,cfg,bs):
    base,gates,macro_count=graph_with_transit(env,s,g,cfg,bs,True)
    xy,off,nb,du=base;n=len(s);src=np.repeat(np.arange(len(xy)),np.diff(off))
    pairs=[np.stack([src,nb],axis=1)];portals=[]
    for q,l,h,yl,yh in gates:
        mid=(yl+yh)/2;spots=np.flatnonzero((abs(xy[:,1-q]-mid)<1e-8)&(xy[:,q]>=l-3.)&(xy[:,q]<=h+3.)&((xy[:,q]<l-cfg.r_agent)|(xy[:,q]>h+cfg.r_agent)))
        portals.extend(spots.tolist())
        # Main targets: entrances/exits against start and goal nodes.
        a,b=np.meshgrid(np.arange(2*n),spots)
        p=np.stack([a.ravel(),b.ravel()],axis=1)
        keep=(p[:,0]!=p[:,1])&(np.linalg.norm(xy[p[:,0]]-xy[p[:,1]],axis=1)<=7.5)
        p=p[keep];p=p[clearance(xy[p[:,0]],xy[p[:,1]],env,cfg.r_agent)];pairs.append(p)
    # Connect portal berths across same room if unobstructed and short
    # enough to avoid adding unbounded long edges.
    pp=np.unique(portals).astype(int)
    if len(pp):
        a,b=np.meshgrid(pp,pp);p=np.stack([a.ravel(),b.ravel()],axis=1)
        keep=(p[:,0]<p[:,1])&(np.linalg.norm(xy[p[:,0]]-xy[p[:,1]],axis=1)<=8.)
        p=p[keep];p=p[clearance(xy[p[:,0]],xy[p[:,1]],env,cfg.r_agent)];pairs.append(p)
    p=np.unique(np.sort(np.concatenate(pairs),axis=1),axis=0);p=np.concatenate([p,p[:,::-1]])
    p=p[np.lexsort((p[:,1],p[:,0]))];L=np.linalg.norm(xy[p[:,0]]-xy[p[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));tr=v/cfg.a_max
    T=2*tr+np.divide(np.maximum(0,L-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    return (xy,np.r_[0,np.cumsum(np.bincount(p[:,0],minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(p[:,1],dtype=np.int32),np.maximum(1,np.ceil(T/bs-1e-12)).astype(np.int32)),gates,macro_count+len(p)-len(src)
