"""Capacity-aware transit edges and event windows, for true one-lane wall gaps.
No map modification. Every new edge is checked with original disc clearance.
Window restrictions are experimental search constraints, not safety proofs.
"""
from __future__ import annotations
import pathlib,sys,math
import numpy as np
from scipy.spatial import cKDTree
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v44'))
from graph import enhanced_build, clearance

def corridors(env,r):
    out=[]
    rect=[o for o in env.obstacles if hasattr(o,'xmin')]
    def span(o,q):return (o.xmin,o.xmax) if q==0 else (o.ymin,o.ymax)
    for q in (0,1):
        for a in rect:
            for b in rect:
                aa,ab=span(a,1-q);ba,bb=span(b,1-q)
                if not 2*r+1e-6<ba-ab<=4*r+1e-8:continue
                l,h=span(a,q);l2,h2=span(b,q);lo=max(l,l2);hi=min(h,h2)
                if hi-lo>.5:out.append((q,lo,hi,ab+r,ba-r))
    return sorted(set(out))

def graph_with_transit(env,s,g,cfg,bin_s,macros=True):
    base=enhanced_build(env,s,g,cfg,bin_s,.75,'lanes')
    gates=corridors(env,cfg.r_agent)
    if not macros or not gates:return base,gates,0
    xy,off,nb,du=base; r=cfg.r_agent;n=len(s)
    src=np.repeat(np.arange(len(xy)),np.diff(off))
    pairs=[np.stack([src,nb],axis=1)]
    points=[];lines=[]
    for q,l,h,yl,yh in gates:
        mid=(yl+yh)/2
        # staggered holding berths remain outside throat; retain old graph.
        pos=[l-r-.08-d for d in (0.,.75,1.5,2.25)]+[h+r+.08+d for d in (0.,.75,1.5,2.25)]
        pp=np.zeros((len(pos),2));pp[:,q]=pos;pp[:,1-q]=mid
        pp=pp[np.all(pp>=r,axis=1)&np.all(pp<=np.asarray(env.bounds)-r,axis=1)]
        pp=pp[clearance(pp,pp,env,r)]
        points.extend(pp);lines.append((q,l,h,pp))
    if points:
        pp=np.unique(np.asarray(points),axis=0)
        # Use precise centerlines, never snap to near-but-offset positions.
        dd,_=cKDTree(xy).query(pp)
        xy=np.ascontiguousarray(np.concatenate([xy,pp[dd>1e-7]]))
    tree=cKDTree(xy);extra=tree.query_pairs(2.2875,output_type='ndarray')
    pairs.append(extra)
    count=0
    for q,l,h,pp in lines:
        _,ids=tree.query(pp)
        left=ids[xy[ids,q]<l];right=ids[xy[ids,q]>h]
        if len(left) and len(right):
            a,b=np.meshgrid(left,right);p=np.stack([a.ravel(),b.ravel()],axis=1)
            pairs.append(p);count+=len(p)
    p=np.unique(np.sort(np.concatenate(pairs),axis=1),axis=0)
    p=p[clearance(xy[p[:,0]],xy[p[:,1]],env,r)]
    p=np.concatenate([p,p[:,::-1]]);p=p[np.lexsort((p[:,1],p[:,0]))]
    L=np.linalg.norm(xy[p[:,0]]-xy[p[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));tr=v/cfg.a_max
    T=2*tr+np.divide(np.maximum(0,L-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    return (xy,np.r_[0,np.cumsum(np.bincount(p[:,0],minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(p[:,1],dtype=np.int32),np.maximum(1,np.ceil(T/bin_s-1e-12)).astype(np.int32)),gates,count

def crossing_data(graph,gates,cfg):
    xy,off,nb,du=graph;src=np.repeat(np.arange(len(xy)),np.diff(off));a=xy[src];b=xy[nb]
    data=[]
    for q,l,h,yl,yh in gates:
        x=(l+h)/2
        iscross=(a[:,q]<x)!=(b[:,q]<x); ix=np.flatnonzero(iscross)
        f=(x-a[ix,q])/(b[ix,q]-a[ix,q])
        y=a[ix,1-q]+f*(b[ix,1-q]-a[ix,1-q]);ok=(y>=yl-1e-7)&(y<=yh+1e-7)
        ix=ix[ok];f=f[ok];L=np.linalg.norm(b[ix]-a[ix],axis=1)
        v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));ta=v/cfg.a_max;T=2*ta+(L-v*v/cfg.a_max)/v
        dist=f*L;w=.5*cfg.a_max*ta**2
        tp=np.where(dist<w,np.sqrt(2*dist/cfg.a_max),np.where(dist>L-w,T-np.sqrt(2*np.maximum(0,L-dist)/cfg.a_max),ta+(dist-w)/v))
        offset=tp/T*du[ix]
        data.append((ix,np.sign(b[ix,q]-a[ix,q]).astype(int),offset))
    return data

def windows(graph,gates,cfg,cap,phase):
    # Crossing event windows on continuous primitive midpoint time. These
    # are conservative deliberate direction ordering constraints; not
    # collision certificates. No phase -> no restriction.
    E=len(graph[2]);lo=np.zeros(E,np.int32);hi=np.full(E,cap,np.int32)
    if phase is None:return lo,hi
    for (ix,di,offset),(first,split) in zip(crossing_data(graph,gates,cfg),phase):
        # disjoint midpoint phases separated by one bin; actual safety
        # is checked independently even for same-direction movement.
        aa=np.where(di==first,0,split+1);bb=np.where(di==first,split,cap)
        lo[ix]=np.maximum(lo[ix],np.ceil(aa-offset-1e-9).astype(np.int32))
        hi[ix]=np.minimum(hi[ix],np.floor(bb-offset+1e-9).astype(np.int32))
    return lo,hi

def terminal_roles(s,g,gates,r):
    # A goal in a one-lane throat can block the complete cross-section.
    # Near-entrance goals are a weaker heuristic; not proof of blockage.
    n=len(s);start=np.zeros(n,int);goal=np.zeros(n,int);cross=np.zeros(n,int)
    count=[]
    for q,l,h,yl,yh in gates:
        x=(l+h)/2
        sm=(s[:,q]>=l-r)&(s[:,q]<=h+r)&(s[:,1-q]>=yl-r)&(s[:,1-q]<=yh+r)
        gm=(g[:,q]>=l-r)&(g[:,q]<=h+r)&(g[:,1-q]>=yl-r)&(g[:,1-q]<=yh+r)
        start+=sm;goal+=gm;cross+=(s[:,q]<x)!=(g[:,q]<x)
        count.append(dict(axis=q,span=[l,h],lateral_center_span=[yl,yh],start_in= int(sm.sum()),goal_in=int(gm.sum()),positive=int(np.sum((s[:,q]<x)&(g[:,q]>x))),negative=int(np.sum((s[:,q]>x)&(g[:,q]<x)))))
    return start,goal,cross,count
