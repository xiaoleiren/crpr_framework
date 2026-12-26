from __future__ import annotations

import numpy as np
from math import hypot

from src.config import CRPRConfig


def radial_clip(vector: np.ndarray, radius: float, epsilon: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= radius:
        return vector.copy()
    scale = radius / max(norm, epsilon)
    return vector * scale


def kinematics_within_limits(path: np.ndarray, cfg: CRPRConfig, atol: float = 1e-9) -> bool:
    if len(path) <= 1:
        return True

    velocities = np.diff(path, axis=0) / cfg.dt
    if np.any(np.linalg.norm(velocities, axis=1) > cfg.v_max + atol):
        return False

    if len(velocities) <= 1:
        return True

    accelerations = np.diff(velocities, axis=0) / cfg.dt
    return not np.any(np.linalg.norm(accelerations, axis=1) > cfg.a_max + atol)


def bidirectional_kinematic_projection(
    path: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    cfg: CRPRConfig,
) -> np.ndarray:
    """
    Paper-aligned double-pass projection:
    1) forward velocity clipping
    2) backward acceleration clipping

    We additionally pin both endpoints to preserve the planning problem.
    """
    out = path.copy()
    out[0] = start.copy()
    out[-1] = goal.copy()

    if len(out) <= 2:
        return out

    # Scalar inner loop avoids allocating an array for every waypoint.
    velocities = np.empty((len(out)-1,2),dtype=float)
    for k in range(len(out)-1):
        vx=(out[k+1,0]-out[k,0])/cfg.dt
        vy=(out[k+1,1]-out[k,1])/cfg.dt
        scale=min(1.,cfg.v_max/max(hypot(vx,vy),1e-12))
        vx*=scale; vy*=scale
        velocities[k]=(vx,vy)
        if k+1<len(out)-1:
            out[k+1]=(out[k,0]+vx*cfg.dt,out[k,1]+vy*cfg.dt)
    for k in range(len(velocities)-1,0,-1):
        ax=(velocities[k,0]-velocities[k-1,0])/cfg.dt
        ay=(velocities[k,1]-velocities[k-1,1])/cfg.dt
        scale=min(1.,cfg.a_max/max(hypot(ax,ay),1e-12))
        velocities[k]=velocities[k-1]+np.array([ax*scale,ay*scale])*cfg.dt
    recon=np.vstack([start,start+np.cumsum(velocities,axis=0)*cfg.dt])
    recon += np.linspace(0.,1.,len(recon))[:,None]*(goal-recon[-1])
    recon[0] = start.copy()
    recon[-1] = goal.copy()
    # Endpoint correction can reintroduce speed violations. Blend toward
    # the constant-velocity segment only when necessary and when the fixed
    # horizon admits that segment. Collision feasibility is checked separately.
    if not kinematics_within_limits(recon, cfg):
        straight = np.linspace(start, goal, len(recon))
        if kinematics_within_limits(straight, cfg):
            lo, hi = 0.0, 1.0
            for _ in range(32):
                mid = (lo + hi) / 2
                candidate = straight + mid * (recon - straight)
                if kinematics_within_limits(candidate, cfg):
                    lo = mid
                else:
                    hi = mid
            recon = straight + lo * (recon - straight)
    return recon
