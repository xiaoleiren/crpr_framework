from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.collision import CollisionCache, swept_feasible
from src.config import CRPRConfig
from src.environment import Environment
from src.kinematic import bidirectional_kinematic_projection, radial_clip
from src.objective import compute_phi, local_conflict_contribution, sum_of_costs, LexicographicScore, lexicographically_better
from src.swept_repair import pure_swept_repulsion
from src.geometry import rect_escape, signed_rect_distance, escape_batch
import time


@dataclass
class RepairResult:
    trajectory: Optional[np.ndarray]
    feasible: bool
    passes_used: int
    phi_history: list[float]


def obstacle_repulsion(point, env, epsilon, radius=0.3):
    grad = np.zeros(2)
    for rect in env.obstacles:
        d, normal = rect_escape(point,rect)
        grad += max(0.0,radius-d)/(radius+epsilon)*normal
    return grad


def boundary_repulsion(point, env, epsilon, radius=0.3):
    d = np.array([point[0],env.width-point[0],point[1],env.height-point[1]])
    normals = np.array([[1,0],[-1,0],[0,1],[0,-1]])
    return (np.maximum(0,radius-d)[:,None]*normals).sum(axis=0)/(radius+epsilon)


def project_point_feasible(
    point: np.ndarray,
    env: Environment,
    radius: float,
    epsilon: float,
    max_iters: int = 12,
) -> np.ndarray:
    x = env.project_to_bounds(point, margin=radius)

    for _ in range(max_iters):
        if env.in_bounds(x, radius) and not env.collides_with_obstacle(x, radius):
            return x

        grad = np.zeros(2, dtype=float)
        grad += obstacle_repulsion(x, env, epsilon, radius)
        grad += boundary_repulsion(x, env, epsilon, radius)

        norm = float(np.linalg.norm(grad))
        if norm <= 1e-12:
            break

        step = min(radius * 0.5, 0.1)
        x = x + step * grad / norm
        x = env.project_to_bounds(x, margin=radius)

    return env.project_to_bounds(x, margin=radius)


def _project_path(path, env, radius, epsilon, deadline):
    out=np.clip(path,radius,np.asarray(env.bounds)-radius)
    for _ in range(12):
        if time.perf_counter()>=deadline: return None
        grad=np.zeros_like(out)
        invalid=np.zeros(len(out),dtype=bool)
        for obstacle in env.obstacles:
            d,normal=escape_batch(out,obstacle)
            invalid |= d<radius-1e-12
            grad+=np.maximum(0,radius-d)[:,None]*normal/(radius+epsilon)
        norms=np.linalg.norm(grad,axis=1)
        active=invalid&(norms>1e-12)
        if not active.any(): break
        out[active]+=min(radius*.5,.1)*grad[active]/norms[active,None]
        out=np.clip(out,radius,np.asarray(env.bounds)-radius)
    return out


def _repulsion_field(path, paths, target, env, cfg):
    q=path[None,:,:]-paths
    distance=np.linalg.norm(q,axis=-1)
    mask=(distance<2*cfg.r_agent)
    mask[target]=False
    normals=np.divide(q,distance[:,:,None],out=np.zeros_like(q),where=distance[:,:,None]>0)
    for j,k in np.argwhere(mask & (distance==0)):
        normals[j,k]=[1. if target<j else -1.,0.]
    if cfg.repair_field in {"smoothed","smoothed_swept"}:
        # Unitless outward direction with finite contact-scale displacement.
        weight=distance/(distance+cfg.epsilon)
        weight[distance==0]=1.
    else:
        weight=np.maximum(0,2*cfg.r_agent-distance)/(2*cfg.r_agent+cfg.epsilon)
    field=(normals*weight[:,:,None]*mask[:,:,None]).sum(axis=0)
    if cfg.repair_field=="smoothed_swept":
        field+=pure_swept_repulsion(path,paths,target,cfg.r_agent)
    for r in env.obstacles:
        d,normal=escape_batch(path,r)
        weight=(d<cfg.r_agent).astype(float) if cfg.repair_field in {"smoothed","smoothed_swept"} else np.maximum(0.,cfg.r_agent-d)/(cfg.r_agent+cfg.epsilon)
        field+=weight[:,None]*normal
    for side,normal in [(path[:,0],[1,0]),(env.width-path[:,0],[-1,0]),
                        (path[:,1],[0,1]),(env.height-path[:,1],[0,-1])]:
        field+=np.maximum(0,cfg.r_agent-side)[:,None]*np.asarray(normal)/(cfg.r_agent+cfg.epsilon)
    return field


def repair_l_beta(
    candidate: np.ndarray,
    current_paths: np.ndarray,
    target: int,
    goals: np.ndarray,
    env: Environment,
    cfg: CRPRConfig,
    cache: Optional[CollisionCache] = None,
    deadline: float = float("inf"),
    goal_from: int | None = None,
    oracle=None,
    base_phi=None,
) -> RepairResult:
    trajectory = candidate.copy()
    hold = len(trajectory)-1 if goal_from is None else goal_from
    start = current_paths[target, 0].copy()
    goal = goals[target].copy()
    phi_history: list[float] = []

    trajectory[0] = start
    trajectory[-1] = goal
    trajectory = _project_path(trajectory,env,cfg.r_agent,cfg.epsilon,deadline)
    if trajectory is None: return RepairResult(None,False,0,[])
    trajectory[0]=start; trajectory[hold:]=goal

    if base_phi is None:
        base_phi=compute_phi(current_paths,env,cfg.r_agent,cfg.dt)
    base_local=local_conflict_contribution(current_paths,target,env,cfg.r_agent,cfg.dt)
    best_path=None; best_score=None
    for pass_idx in range(1, cfg.K + 1):
        if time.perf_counter() >= deadline:
            return RepairResult(None, False, len(phi_history), phi_history)
        trajectory = bidirectional_kinematic_projection(trajectory, start, goal, cfg)

        field=_repulsion_field(trajectory,current_paths,target,env,cfg)
        scale=np.maximum(1.,np.linalg.norm(field,axis=1,keepdims=True))
        displaced=trajectory+cfg.beta*cfg.d_max*field/scale
        displaced=_project_path(displaced,env,cfg.r_agent,cfg.epsilon,deadline)
        if displaced is None: return RepairResult(None,False,len(phi_history),phi_history)
        displaced=bidirectional_kinematic_projection(displaced,start,goal,cfg)
        displaced=_project_path(displaced,env,cfg.r_agent,cfg.epsilon,deadline)
        if displaced is None: return RepairResult(None,False,len(phi_history),phi_history)
        displaced[0]=start; displaced[hold:]=goal

        trial = current_paths.copy()
        trial[target] = displaced
        # In the opt-in mode, local ranking uses the exact swept objective;
        # CRPR.run retains its full FCL gate on accepted incumbent updates.
        # A local repair result never claims global feasibility in this mode.
        feasible=False
        if not cfg.repair_defer_global_check:
            feasible, _ = swept_feasible(trial, env, cfg.r_agent, cache, oracle=oracle)
        local_phi=local_conflict_contribution(trial,target,env,cfg.r_agent,cfg.dt)
        phi = max(0.,base_phi-base_local+local_phi)
        phi_history.append(phi)

        trajectory = displaced
        if cfg.repair_best_pass:
            score=LexicographicScore(local_phi,sum_of_costs(displaced))
            if best_score is None or lexicographically_better(score,best_score):
                best_score=score; best_path=displaced.copy()
            # Local clearance achieved; other agents may still collide.
            # Do NOT report joint feasibility, and keep the outer FCL gate.
            if not feasible and local_phi==0.:
                return RepairResult(best_path,False,pass_idx,phi_history)
        if feasible:
            return RepairResult(
                trajectory=trajectory,
                feasible=True,
                passes_used=pass_idx,
                phi_history=phi_history,
            )

    return RepairResult(
        trajectory=(best_path if cfg.repair_best_pass and best_path is not None else trajectory),
        feasible=False,
        passes_used=cfg.K,
        phi_history=phi_history,
    )