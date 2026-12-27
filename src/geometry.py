from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Rectangle:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def contains(self, point: np.ndarray) -> bool:
        return bool(
            self.xmin <= point[0] <= self.xmax and self.ymin <= point[1] <= self.ymax
        )

    def nearest_point(self, point: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.clip(point[0], self.xmin, self.xmax),
                np.clip(point[1], self.ymin, self.ymax),
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class Circle:
    """Planar cross-section of a cylindrical obstacle."""
    cx: float
    cy: float
    radius: float

    def __post_init__(self):
        if not np.isfinite([self.cx, self.cy, self.radius]).all() or self.radius <= 0:
            raise ValueError("Invalid circle")

    @property
    def center(self):
        return np.array([self.cx, self.cy], dtype=float)

    @property
    def xmin(self): return self.cx-self.radius
    @property
    def ymin(self): return self.cy-self.radius
    @property
    def xmax(self): return self.cx+self.radius
    @property
    def ymax(self): return self.cy+self.radius

    def contains(self, point):
        return bool(np.linalg.norm(point-self.center) <= self.radius)

    def nearest_point(self, point):
        delta = np.asarray(point)-self.center
        norm = float(np.linalg.norm(delta))
        return self.center + delta * min(1.0, self.radius/norm) if norm else self.center


Obstacle = Rectangle | Circle


def pairwise_sup_distance(path_a: np.ndarray, path_b: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(path_a - path_b, axis=1)))


def point_to_rect_distance(point: np.ndarray, rect: Obstacle) -> float:
    nearest = rect.nearest_point(point)
    return float(np.linalg.norm(point - nearest))


def orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def on_segment(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    return bool(
        min(a[0], c[0]) - 1e-9 <= b[0] <= max(a[0], c[0]) + 1e-9
        and min(a[1], c[1]) - 1e-9 <= b[1] <= max(a[1], c[1]) + 1e-9
    )


def segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    o1 = orientation(a1, a2, b1)
    o2 = orientation(a1, a2, b2)
    o3 = orientation(b1, b2, a1)
    o4 = orientation(b1, b2, a2)

    if (o1 > 0 > o2 or o1 < 0 < o2) and (o3 > 0 > o4 or o3 < 0 < o4):
        return True
    if abs(o1) < 1e-9 and on_segment(a1, b1, a2):
        return True
    if abs(o2) < 1e-9 and on_segment(a1, b2, a2):
        return True
    if abs(o3) < 1e-9 and on_segment(b1, a1, b2):
        return True
    if abs(o4) < 1e-9 and on_segment(b1, a2, b2):
        return True
    return False


def point_to_segment_distance(point: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(point - seg_a))
    t = float(np.clip(np.dot(point - seg_a, ab) / denom, 0.0, 1.0))
    proj = seg_a + t * ab
    return float(np.linalg.norm(point - proj))


def segment_to_segment_distance(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> float:
    if segments_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        point_to_segment_distance(a1, b1, b2),
        point_to_segment_distance(a2, b1, b2),
        point_to_segment_distance(b1, a1, a2),
        point_to_segment_distance(b2, a1, a2),
    )


def segment_to_rect_distance(seg_a: np.ndarray, seg_b: np.ndarray, rect: Obstacle) -> float:
    """Distance to a closed obstacle; legacy name supports circles too."""
    if isinstance(rect, Circle):
        d = seg_b-seg_a
        dd = float(d @ d)
        t = np.clip(float((rect.center-seg_a) @ d)/dd, 0, 1) if dd else 0.
        return max(0., float(np.linalg.norm(seg_a + t*d - rect.center)) - rect.radius)
    if rect.contains(seg_a) or rect.contains(seg_b):
        return 0.0
    corners = [
        np.array([rect.xmin, rect.ymin], dtype=float),
        np.array([rect.xmax, rect.ymin], dtype=float),
        np.array([rect.xmax, rect.ymax], dtype=float),
        np.array([rect.xmin, rect.ymax], dtype=float),
    ]
    edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ]
    if any(segments_intersect(seg_a, seg_b, e0, e1) for e0, e1 in edges):
        return 0.0
    distances = [point_to_rect_distance(seg_a, rect), point_to_rect_distance(seg_b, rect)]
    distances.extend(segment_to_segment_distance(seg_a, seg_b, e0, e1) for e0, e1 in edges)
    return float(min(distances))


def polyline_length(polyline: np.ndarray) -> float:
    if len(polyline) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(polyline, axis=0), axis=1)))


def sample_polyline_by_arclength(polyline: np.ndarray, distances: np.ndarray) -> np.ndarray:
    if len(polyline) == 1:
        return np.repeat(polyline, len(distances), axis=0)
    seg_lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = cumulative[-1]
    if total <= 1e-12:
        return np.repeat(polyline[[0]], len(distances), axis=0)
    distances = np.clip(distances, 0.0, total)
    # The original per-sample interpolation, vectorized over timestamps.
    # searchsorted(side="right") and zero-length segment treatment are unchanged.
    seg = np.minimum(np.searchsorted(cumulative, distances, side="right")-1,
                     len(seg_lengths)-1)
    local_len = seg_lengths[seg]
    alpha = np.divide(distances-cumulative[seg], local_len,
                      out=np.zeros_like(distances), where=local_len>1e-12)
    return (1.-alpha[:,None])*polyline[seg]+alpha[:,None]*polyline[seg+1]


def time_align_paths(polylines: Sequence[np.ndarray], dt: float, nominal_speed: float) -> Tuple[np.ndarray, np.ndarray, float]:
    durations: List[float] = []
    lengths: List[float] = []
    for polyline in polylines:
        length = polyline_length(polyline)
        lengths.append(length)
        durations.append(max(length / max(nominal_speed, 1e-9), dt))
    t_max = max(durations)
    m = int(np.ceil(t_max / dt)) + 1
    aligned = np.zeros((len(polylines), m, 2), dtype=float)
    arrival_times = np.array(durations, dtype=float)
    time_grid = np.arange(m, dtype=float) * dt
    for i, polyline in enumerate(polylines):
        length = lengths[i]
        duration = durations[i]
        if length <= 1e-12:
            aligned[i] = polyline[-1]
            continue
        active = time_grid <= duration + 1e-12
        active_times = np.clip(time_grid[active], 0.0, duration)
        distances = (active_times / max(duration, 1e-12)) * length
        aligned[i, active] = sample_polyline_by_arclength(polyline, distances)
        aligned[i, ~active] = polyline[-1]
    return aligned, arrival_times, t_max


def compute_makespan(aligned_paths: np.ndarray, goals: np.ndarray, dt: float, atol: float = 1e-3) -> float:
    last_arrival = 0.0
    for i in range(aligned_paths.shape[0]):
        reached = np.linalg.norm(aligned_paths[i] - goals[i], axis=1) <= atol
        if np.any(reached):
            not_reached = np.flatnonzero(~reached)
            first_idx = min(int(not_reached[-1])+1,len(reached)-1) if len(not_reached) else 0
            last_arrival = max(last_arrival, first_idx * dt)
        else:
            last_arrival = max(last_arrival, (aligned_paths.shape[1] - 1) * dt)
    return float(last_arrival)


def signed_rect_distance(points: np.ndarray, rect: Obstacle) -> np.ndarray:
    """Signed Euclidean distance (metres), negative inside the obstacle."""
    p = np.asarray(points)
    if isinstance(rect, Circle):
        return np.linalg.norm(p-rect.center, axis=-1)-rect.radius
    lo = np.array([rect.xmin, rect.ymin])
    hi = np.array([rect.xmax, rect.ymax])
    outside = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    inside = np.min(np.minimum(p - lo, hi - p), axis=-1)
    return np.linalg.norm(outside, axis=-1) - np.maximum(inside, 0.0)


def rect_escape(point: np.ndarray, rect: Obstacle) -> tuple[float, np.ndarray]:
    """Signed clearance and unit outward normal, deterministic tie resolution."""
    p = np.asarray(point, dtype=float)
    if isinstance(rect, Circle):
        delta = p-rect.center
        d = float(np.linalg.norm(delta))
        return d-rect.radius, delta/d if d else np.array([1.,0.])
    if rect.contains(p):
        distances = [p[0]-rect.xmin, rect.xmax-p[0], p[1]-rect.ymin, rect.ymax-p[1]]
        normals = np.array([[-1,0],[1,0],[0,-1],[0,1]], dtype=float)
        i = int(np.argmin(distances))
        return -float(distances[i]), normals[i]
    delta = p - rect.nearest_point(p)
    d = float(np.linalg.norm(delta))
    return d, delta/d


def escape_batch(points, obstacle):
    """Vectorized signed clearance and outward normal, same ties as rect_escape."""
    p=np.asarray(points,dtype=float)
    if isinstance(obstacle,Circle):
        delta=p-obstacle.center; d=np.linalg.norm(delta,axis=-1)
        normal=np.divide(delta,d[...,None],out=np.zeros_like(delta),where=d[...,None]>0)
        normal[d==0]=[1.,0.]
        return d-obstacle.radius,normal
    lo=np.array([obstacle.xmin,obstacle.ymin]); hi=np.array([obstacle.xmax,obstacle.ymax])
    delta=p-np.clip(p,lo,hi); d=np.linalg.norm(delta,axis=-1)
    ds=np.stack((p[...,0]-lo[0],hi[0]-p[...,0],p[...,1]-lo[1],hi[1]-p[...,1]),axis=-1)
    idx=np.argmin(ds,axis=-1); normals=np.array([[-1,0],[1,0],[0,-1],[0,1]],dtype=float)
    normal=np.divide(delta,d[...,None],out=np.zeros_like(delta),where=d[...,None]>0)
    return np.where(d>0,d,-np.min(ds,axis=-1)),np.where((d>0)[...,None],normal,normals[idx])


def synchronized_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum centre distance at the SAME interpolated time in each interval."""
    q = a[..., :-1, :] - b[..., :-1, :]
    w = np.diff(a, axis=-2) - np.diff(b, axis=-2)
    ww = np.sum(w*w, axis=-1)
    tau = np.clip(np.divide(-np.sum(q*w, axis=-1), ww, out=np.zeros_like(ww), where=ww>0), 0, 1)
    return np.linalg.norm(q+tau[...,None]*w, axis=-1)


def swept_rect_distances(path: np.ndarray, rect: Obstacle) -> np.ndarray:
    """Exact distance from each consecutive swept segment to closed obstacle."""
    return swept_obstacle_segment_distances(path[:-1],path[1:],rect)


def swept_obstacle_segment_distances(a: np.ndarray,b: np.ndarray,rect: Obstacle) -> np.ndarray:
    """Exact distance for arbitrary independent segment endpoint arrays."""
    if isinstance(rect,Circle):
        v=b-a;q=rect.center-a
        vv=np.sum(v*v,axis=1)
        t=np.clip(np.divide(np.sum(q*v,axis=1),vv,out=np.zeros_like(vv),where=vv>0),0.,1.)
        return np.maximum(0.,np.linalg.norm(q-t[:,None]*v,axis=1)-rect.radius)
    v = b-a
    lo = np.array([rect.xmin, rect.ymin]); hi = np.array([rect.xmax, rect.ymax])
    nonzero = v != 0
    t0 = np.divide(lo-a,v,out=np.full_like(v,-np.inf),where=nonzero)
    t1 = np.divide(hi-a,v,out=np.full_like(v,np.inf),where=nonzero)
    enter = np.maximum(np.max(np.minimum(t0,t1),axis=1),0.0)
    leave = np.minimum(np.min(np.maximum(t0,t1),axis=1),1.0)
    parallel_out = np.any((~nonzero)&((a<lo)|(a>hi)),axis=1)
    hit = (enter<=leave)&~parallel_out
    d = np.minimum(np.maximum(signed_rect_distance(a,rect),0),np.maximum(signed_rect_distance(b,rect),0))
    vv = np.sum(v*v,axis=1)
    for corner in ([lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]):
        q = np.asarray(corner)-a
        t = np.clip(np.divide(np.sum(q*v,axis=1),vv,out=np.zeros_like(vv),where=vv>0),0,1)
        d = np.minimum(d,np.linalg.norm(q-t[:,None]*v,axis=1))
    return np.where(hit,0.0,d)
