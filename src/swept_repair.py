"""Local guidance for collisions missed by a waypoint-only repulsive field."""
from __future__ import annotations
import numpy as np


def pure_swept_repulsion(path: np.ndarray, paths: np.ndarray, target: int,
                         radius: float) -> np.ndarray:
    """Dimensionless, target-only repair impulse for strictly swept-only hits.

    At each synchronized interval minimum, distribute the outward normal
    to its adjacent waypoints with barycentric weights (1-tau, tau).
    We do not add duplicate waypoint impulses for pairs already in collision
    at either interval endpoint. Exact coincidence chooses a deterministic
    relative-velocity perpendicular (antisymmetric under exchanging agents).
    This is guidance, not a collision certificate or kinematic projection.
    """
    q = path[None, :, :] - paths
    a = q[:, :-1]
    b = q[:, 1:]
    w = b - a
    d0 = np.linalg.norm(a, axis=-1)
    d1 = np.linalg.norm(b, axis=-1)
    ww = np.sum(w * w, axis=-1)
    tau = np.clip(np.divide(-np.sum(a * w, axis=-1), ww,
                            out=np.zeros_like(ww), where=ww > 0), 0., 1.)
    closest = a + tau[..., None] * w
    dist = np.linalg.norm(closest, axis=-1)
    threshold = 2. * radius - 1e-12
    mask = (d0 >= threshold) & (d1 >= threshold) & (dist < threshold)
    mask[target] = False
    normal = np.divide(closest, dist[..., None], out=np.zeros_like(closest),
                       where=dist[..., None] > 1e-12)
    zero = mask & (dist <= 1e-12)
    if zero.any():
        wn = np.sqrt(ww[zero])
        vectors = w[zero]
        perp = np.stack((-vectors[:, 1], vectors[:, 0]), axis=-1)
        normal[zero] = np.divide(perp, wn[:, None], out=np.zeros_like(perp),
                                 where=wn[:, None] > 0)
    normal *= mask[..., None]
    out = np.zeros_like(path, dtype=float)
    out[:-1] += np.sum(normal * (1. - tau)[..., None], axis=0)
    out[1:] += np.sum(normal * tau[..., None], axis=0)
    return out
