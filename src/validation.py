"""Final acceptance independent of candidate-pair cache; disc/AABB model only."""
from __future__ import annotations
import numpy as np
from src.geometry import Circle,segment_to_rect_distance,swept_obstacle_segment_distances
from src.time_broadphase import time_block_bounds,overlapping_blocks,block_segments

def _point_segment_batch(p,a,b):
    v=b-a; q=p-a
    vv=np.sum(v*v,axis=-1)
    t=np.clip(np.divide(np.sum(q*v,axis=-1),vv,out=np.zeros_like(vv,dtype=float),where=vv>0),0,1)
    return np.linalg.norm(q-t[...,None]*v,axis=-1)

def _reference_distances(a,b,obstacle):
    """Independent vectorized segment/closed-obstacle reference.
    Rectangle edges use endpoint-to-segment minima plus orientation tests.
    """
    if isinstance(obstacle,Circle):
        return np.maximum(0.,_point_segment_batch(obstacle.center,a,b)-obstacle.radius)
    lo=np.array([obstacle.xmin,obstacle.ymin]);hi=np.array([obstacle.xmax,obstacle.ymax])
    inside=np.all((a>=lo)&(a<=hi),axis=-1)|np.all((b>=lo)&(b<=hi),axis=-1)
    result=np.full(len(a),np.inf)
    corners=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
    def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    for c,d in zip(corners,np.roll(corners,-1,axis=0)):
        v=b-a;w=d-c
        o1,o2=cross(v,c-a),cross(v,d-a)
        o3,o4=cross(w,a-c),cross(w,b-c)
        box_overlap=np.all(np.maximum(a,b)>=np.minimum(c,d),axis=-1)&np.all(np.maximum(c,d)>=np.minimum(a,b),axis=-1)
        intersects=box_overlap&(o1*o2<=0)&(o3*o4<=0)
        dist=np.minimum.reduce([_point_segment_batch(a,np.broadcast_to(c,a.shape),np.broadcast_to(d,a.shape)),
              _point_segment_batch(b,np.broadcast_to(c,a.shape),np.broadcast_to(d,a.shape)),
              _point_segment_batch(c,a,b),_point_segment_batch(d,a,b)])
        result=np.minimum(result,np.where(intersects,0.,dist))
    return np.where(inside,0.,result)


def validate_trajectory(paths, starts, goals, env, cfg, atol=1e-9):
    """Independent exhaustive pair scan and rectangle reference checker.
    Report finite-difference constraints separately from geometric feasibility.
    """
    p = np.asarray(paths, dtype=float)
    if p.ndim != 3 or p.shape != (len(starts), p.shape[1],2) or p.shape[1]<2 or not np.isfinite(p).all():
        return dict(geometry_ok=False, endpoint_ok=False, kinematic_ok=False, valid_output=False)
    r = cfg.r_agent
    geo = bool(np.all(p>=r) and np.all(p<=np.asarray(env.bounds)-r))
    pair_count=0
    # Whole-path AABBs only exclude impossible interactions; all remaining
    # synchronized segments use the independent relative-motion computation.
    lo,hi=time_block_bounds(p)
    for i in range(len(p)):
        mask=overlapping_blocks(lo,hi,i,2*r)
        for j in range(i+1,len(p)):
            if not mask[j].any(): continue
            ix=block_segments(mask[j],p.shape[1]-1)
            q = p[i,ix]-p[j,ix]
            q1 = p[i,ix+1]-p[j,ix+1]
            delta=q1-q
            norm2=np.einsum('ij,ij->i',delta,delta)
            t=np.clip(np.divide(-np.einsum('ij,ij->i',q,delta),norm2,
                                out=np.zeros_like(norm2),where=norm2>0),0,1)
            closest=q+t[:,None]*delta
            if np.any(np.einsum('ij,ij->i',closest,closest)<(2*r-1e-12)**2):
                geo=False; pair_count+=1
    # Conservative expanded AABB screen; independent scalar reference near contact.
    obstacle_hits=0
    for path in p:
        a,b=path[:-1],path[1:]
        low=np.minimum(a,b); high=np.maximum(a,b)
        for rect in env.obstacles:
            mask=np.flatnonzero((high[:,0]>=rect.xmin-r)&(high[:,1]>=rect.ymin-r)&(low[:,0]<=rect.xmax+r)&(low[:,1]<=rect.ymax+r))
            if not len(mask): continue
            # Exact vectorized closed-obstacle distances, with independent
            # scalar segment reference for numerical-boundary cases.
            d=swept_obstacle_segment_distances(a[mask],b[mask],rect)
            near=np.abs(d-r)<=2e-6
            hit=bool(np.any(d<r-2e-6))
            if not hit and near.any():
                x,y=a[mask[near]],b[mask[near]]; ref=_reference_distances(x,y,rect)
                critical=np.abs(ref-(r-1e-12))<1e-13
                hit=bool(np.any((ref<r-1e-12)&~critical)) or any(
                    segment_to_rect_distance(u,v,rect)<r-1e-12 for u,v in zip(x[critical],y[critical]))
            if hit:
                obstacle_hits+=1;geo=False
    v=np.diff(p,axis=1)/cfg.dt
    a=np.diff(v,axis=1)/cfg.dt
    ve=np.maximum(0,np.linalg.norm(v,axis=-1)-cfg.v_max)
    ae=np.maximum(0,np.linalg.norm(a,axis=-1)-cfg.a_max)
    sv=ve>atol;sa=ae>atol
    se=np.linalg.norm(p[:,0]-starts,axis=-1);ge=np.linalg.norm(p[:,-1]-goals,axis=-1)
    endpoint=bool(np.max(se,initial=0)<=atol and np.max(ge,initial=0)<=atol)
    kin=not bool(sv.any() or sa.any())
    return dict(geometry_ok=geo,endpoint_ok=endpoint,kinematic_ok=kin,valid_output=True,
        colliding_pairs=pair_count,obstacle_hits=obstacle_hits,
        max_start_error_m=float(se.max(initial=0)),max_goal_error_m=float(ge.max(initial=0)),
        max_speed_excess_m_s=float(ve.max(initial=0)),max_acc_excess_m_s2=float(ae.max(initial=0)),
        speed_violating_agents=int(sv.any(axis=1).sum()),acc_violating_agents=int(sa.any(axis=1).sum()),
        speed_violating_samples=int(sv.sum()),acc_violating_samples=int(sa.sum()),
        velocity_samples=sv.size,acceleration_samples=sa.size,validation_agents=len(p))
