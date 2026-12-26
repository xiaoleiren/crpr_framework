from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

import numpy as np

from src.environment import Environment
from src.geometry import swept_rect_distances, synchronized_distances

Pair = Tuple[int, int]


@dataclass
class CollisionCache:
    active_pairs: Set[Pair]
    refresh_every: int
    iteration: int = 0

    def should_full_scan(self) -> bool:
        return self.iteration % self.refresh_every == 0 or not self.active_pairs

    def step(self) -> None:
        self.iteration += 1


def swept_pair_collision(paths: np.ndarray, i: int, j: int, radius: float) -> bool:
    return bool(np.any(synchronized_distances(paths[i], paths[j]) < 2.0 * radius - 1e-12))


def swept_obstacle_collision(path: np.ndarray, env: Environment, radius: float) -> bool:
    return any(np.any(swept_rect_distances(path, rect) < radius - 1e-12)
               for rect in env.obstacles)


def swept_boundary_collision(path: np.ndarray, env: Environment, radius: float) -> bool:
    for k in range(path.shape[0]):
        if not env.in_bounds(path[k], radius):
            return True
    return False


def _segment_cell_keys(a: np.ndarray, b: np.ndarray, cell_size: float, radius: float = 0.0) -> Set[Tuple[int, int]]:
    xmin = int(np.floor((min(a[0], b[0])-radius) / cell_size))
    xmax = int(np.floor((max(a[0], b[0])+radius) / cell_size))
    ymin = int(np.floor((min(a[1], b[1])-radius) / cell_size))
    ymax = int(np.floor((max(a[1], b[1])+radius) / cell_size))
    return {(ix, iy) for ix in range(xmin, xmax + 1) for iy in range(ymin, ymax + 1)}


def candidate_pairs_from_broadphase(paths: np.ndarray, radius: float) -> Set[Pair]:
    buckets: Dict[Tuple[int, int, int], Set[int]] = defaultdict(set)
    cell_size = 2.0 * radius
    for k in range(paths.shape[1] - 1):
        for i in range(paths.shape[0]):
            for cell in _segment_cell_keys(paths[i, k], paths[i, k + 1], cell_size, radius):
                buckets[(k, cell[0], cell[1])].add(i)

    pairs: Set[Pair] = set()
    for agents in buckets.values():
        sorted_agents = sorted(agents)
        for a_idx in range(len(sorted_agents)):
            for b_idx in range(a_idx + 1, len(sorted_agents)):
                pairs.add((sorted_agents[a_idx], sorted_agents[b_idx]))
    return pairs


def swept_feasible(
    paths: np.ndarray,
    env: Environment,
    radius: float,
    cache: Optional[CollisionCache] = None,
    oracle=None,
) -> Tuple[bool, Set[Pair]]:
    if oracle is not None:
        if oracle.env is not env or oracle.radius != radius:
            raise ValueError("FCL oracle geometry does not match query")
        return oracle.feasible(paths)
    if (paths.ndim != 3 or paths.shape[0] == 0 or paths.shape[1] < 2
            or paths.shape[2] != 2 or not np.isfinite(paths).all() or radius <= 0):
        return False, set()
    if np.any(paths < radius) or np.any(paths > np.asarray(env.bounds)-radius):
        return False, set()
    # Cache can prioritize candidates, never exclude newly colliding pairs.
    # Exhaustive pair scan, vectorized over time, avoids stale broadphase omissions.
    colliding_pairs = {(i,j) for i in range(len(paths)) for j in range(i+1,len(paths))
                       if swept_pair_collision(paths,i,j,radius)}
    if colliding_pairs:
        return False, colliding_pairs
    return not any(swept_obstacle_collision(p,env,radius) for p in paths), set()
