from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.environment import Environment
from src.geometry import (
    signed_rect_distance, swept_rect_distances, synchronized_distances,
)


@dataclass(frozen=True)
class LexicographicScore:
    phi: float
    soc: float

    def as_tuple(self) -> Tuple[float, float]:
        return (self.phi, self.soc)


def sum_of_costs(paths: np.ndarray) -> float:
    if paths.ndim == 2:
        return float(np.sum(np.linalg.norm(np.diff(paths, axis=0), axis=1)))
    return float(np.sum(np.linalg.norm(np.diff(paths, axis=1), axis=2)))


def _pair_penalty(a, b, radius, dt):
    # Swept-augmented surrogate: distinct from the v40 waypoint-only equation.
    # dt weights both terms; document this variant before publication.
    d = np.linalg.norm(a-b,axis=-1)
    ds = synchronized_distances(a,b)
    return float(dt*(np.maximum(0,2*radius-d).sum()+np.maximum(0,2*radius-ds).sum()))


def _pair_penalty_at_waypoints(paths, radius, dt):
    return sum(float(dt*np.maximum(0,2*radius-np.linalg.norm(paths[i]-paths[j],axis=-1)).sum())
               for i in range(len(paths)) for j in range(i+1,len(paths)))


def _pair_penalty_swept(paths, radius, dt):
    return sum(float(dt*np.maximum(0,2*radius-synchronized_distances(paths[i],paths[j])).sum())
               for i in range(len(paths)) for j in range(i+1,len(paths)))


def _obstacle_penalty_for_path(path, env, radius, dt):
    dist = np.min(np.minimum(path,np.asarray(env.bounds)-path),axis=-1)
    penalty = np.maximum(0,radius-dist).sum()
    # A disjoint expanded AABB cannot contribute to either penalty.
    lo = path.min(axis=0)-radius
    hi = path.max(axis=0)+radius
    relevant = [r for r in env.obstacles
                if hi[0]>=r.xmin and hi[1]>=r.ymin and lo[0]<=r.xmax and lo[1]<=r.ymax]
    if relevant:
        signed = np.min([signed_rect_distance(path,r) for r in relevant],axis=0)
        swept = np.min([swept_rect_distances(path,r) for r in relevant],axis=0)
        penalty += np.maximum(0,radius-signed).sum()+np.maximum(0,radius-swept).sum()
    return float(dt*penalty)


def compute_phi(paths: np.ndarray, env: Environment, radius: float, dt: float) -> float:
    phi = 0.0

    phi += _pair_penalty_at_waypoints(paths, radius, dt)
    phi += _pair_penalty_swept(paths, radius, dt)

    for i in range(paths.shape[0]):
        phi += _obstacle_penalty_for_path(paths[i], env, radius, dt)

    return float(phi)


def local_conflict_contribution(
    paths: np.ndarray,
    target: int,
    env: Environment,
    radius: float,
    dt: float,
) -> float:
    return (_obstacle_penalty_for_path(paths[target],env,radius,dt)
            + sum(_pair_penalty(paths[target],paths[j],radius,dt)
                  for j in range(len(paths)) if j != target))


def select_target_agent(paths: np.ndarray, env: Environment, radius: float, dt: float,
                        goal_from=None) -> int:
    # A goal-held agent cannot move after its frozen arrival. In active mode
    # charge conflicts to each target only over its editable motion prefix.
    if goal_from is None:
        contributions=np.array([_obstacle_penalty_for_path(p,env,radius,dt) for p in paths])
        for i in range(len(paths)):
            for j in range(i+1,len(paths)):
                value=_pair_penalty(paths[i],paths[j],radius,dt)
                contributions[i]+=value; contributions[j]+=value
        return int(np.argmax(contributions))
    holds=np.asarray(goal_from,dtype=int)
    contributions=np.array([_obstacle_penalty_for_path(p[:h+1],env,radius,dt) if h>0 else 0.
                            for p,h in zip(paths,holds)])
    for i in range(len(paths)):
        for j in range(i+1,len(paths)):
            h=max(holds[i],holds[j])
            if h==0: continue
            a,b=paths[i,:h+1],paths[j,:h+1]
            wp=np.maximum(0,2*radius-np.linalg.norm(a-b,axis=-1))
            sp=np.maximum(0,2*radius-synchronized_distances(a,b))
            for idx in (i,j):
                k=holds[idx]
                if k>0: contributions[idx]+=dt*(wp[:k+1].sum()+sp[:k].sum())
    return int(np.argmax(contributions))


def global_score(paths: np.ndarray, env: Environment, radius: float, dt: float) -> LexicographicScore:
    return LexicographicScore(phi=compute_phi(paths, env, radius, dt), soc=sum_of_costs(paths))


def local_score(
    candidate: np.ndarray,
    paths: np.ndarray,
    target: int,
    env: Environment,
    radius: float,
    dt: float,
) -> LexicographicScore:
    trial = paths.copy()
    trial[target] = candidate
    return LexicographicScore(phi=local_conflict_contribution(trial, target, env, radius, dt), soc=sum_of_costs(candidate))


def lexicographically_better(left: LexicographicScore, right: LexicographicScore, tol: float = 1e-12) -> bool:
    if left.phi < right.phi - tol:
        return True
    if abs(left.phi - right.phi) <= tol and left.soc < right.soc - tol:
        return True
    return False