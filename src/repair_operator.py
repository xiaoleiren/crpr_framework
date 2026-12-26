from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.collision import CollisionCache, swept_feasible
from src.config import CRPRConfig
from src.environment import Environment
from src.kinematic import bidirectional_kinematic_projection, radial_clip
from src.objective import compute_phi, local_conflict_contribution
from src.geometry import rect_escape, signed_rect_distance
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
    invalid=np.zeros(len(out),dtype=bool)
    for r in env.obstacles:
        invalid |= signed_rect_distance(out,r)<radius-1e-12
    for k in np.flatnonzero(invalid):
        if time.perf_counter()>=deadline:
            return None
        out[k]=project_point_feasible(out[k],env,radius,epsilon)
    return out


def _repulsion_field(path, paths, target, env, cfg):
    q=path[None,:,:]-paths
    distance=np.linalg.norm(q,axis=-1)
    mask=(distance<2*cfg.r_agent)
    mask[target]=False
    normals=np.divide(q,distance[:,:,None],out=np.zeros_like(q),where=distance[:,:,None]>0)
    for j,k in np.argwhere(mask & (distance==0)):
        normals[j,k]=[1. if target<j else -1.,0.]
    field=(normals*np.maximum(0,2*cfg.r_agent-distance)[:,:,None]*mask[:,:,None]).sum(axis=0)/(2*cfg.r_agent+cfg.epsilon)
    for r in env.obstacles:
        d=signed_rect_distance(path,r)
        for k in np.flatnonzero(d<cfg.r_agent):
            dist,normal=rect_escape(path[k],r)
            field[k]+=max(0.,cfg.r_agent-dist)/(cfg.r_agent+cfg.epsilon)*normal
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
        feasible, _ = swept_feasible(trial, env, cfg.r_agent, cache, oracle=oracle)
        phi = max(0.,base_phi-base_local+local_conflict_contribution(trial,target,env,cfg.r_agent,cfg.dt))
        phi_history.append(phi)

        trajectory = displaced
        if feasible:
            return RepairResult(
                trajectory=trajectory,
                feasible=True,
                passes_used=pass_idx,
                phi_history=phi_history,
            )

    return RepairResult(
        trajectory=trajectory,
        feasible=False,
        passes_used=cfg.K,
        phi_history=phi_history,
    )