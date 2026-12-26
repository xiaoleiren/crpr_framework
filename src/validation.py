"""Final acceptance independent of candidate-pair cache; disc/AABB model only."""
from __future__ import annotations
import numpy as np
from src.geometry import segment_to_rect_distance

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
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            q = p[i,:-1]-p[j,:-1]
            q1 = p[i,1:]-p[j,1:]
            delta=q1-q
            norm2=np.einsum('ij,ij->i',delta,delta)
            t=np.clip(np.divide(-np.einsum('ij,ij->i',q,delta),norm2,
                                out=np.zeros_like(norm2),where=norm2>0),0,1)
            closest=q+t[:,None]*delta
            if np.any(np.einsum('ij,ij->i',closest,closest)<(2*r-1e-12)**2):
                geo=False; pair_count+=1
    # Conservative expanded AABB screen; exact scalar reference on possible hits.
    obstacle_hits=0
    for path in p:
        a,b=path[:-1],path[1:]
        low=np.minimum(a,b); high=np.maximum(a,b)
        for rect in env.obstacles:
            mask=np.all(high>=np.array([rect.xmin-r,rect.ymin-r]),axis=1)&np.all(low<=np.array([rect.xmax+r,rect.ymax+r]),axis=1)
            if any(segment_to_rect_distance(x,y,rect)<r-1e-12 for x,y in zip(a[mask],b[mask])):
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
