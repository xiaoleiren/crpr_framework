"""Compiled FCL swept-volume oracle for planar, translating equal-radius discs.

A linearly moving sphere sweeps an exact capsule. For two moving discs we use
relative motion (same interpolation parameter for both agents); a capsule
against a stationary sphere is equivalent to the synchronized disc test.
Against a static rectangle use a z-extruded box; against a planar circle use
a sphere at z=0. These 3D primitives have exactly the intended planar
cross-sections in this translation-only model. No sampled-time CCD.
"""
from __future__ import annotations

from importlib.metadata import version
import time
import numpy as np

from src.geometry import Circle, synchronized_distances, swept_rect_distances

# The existing model permits contact but not penetration greater than 1e-12 m.
CONTACT_EPS = 1e-12
# FCL's libccd/GJK can classify near-tangency differently from strict overlap.
# Resolve only this narrow band with exact planar geometry; fail on larger
# disagreements, rather than silently substitute the analytic backend.
BOUNDARY_BAND = 2e-6


class FCLDisagreement(RuntimeError):
    pass


def require_fcl():
    try:
        import fcl
    except ImportError as exc:
        raise RuntimeError("FCL backend requested: install requirements-fcl.txt") from exc
    return fcl


def fcl_version():
    require_fcl()
    return version("python-fcl")


class FCLOracle:
    def __init__(self, env, radius, deadline=float("inf")):
        self.fcl = f = require_fcl()
        self.env = env
        self.radius = radius
        self.deadline = deadline
        self.request = f.CollisionRequest(num_max_contacts=1, enable_contact=False)
        self.origin = f.CollisionObject(f.Sphere(radius))
        self.static = []
        for obs in env.obstacles:
            if isinstance(obs, Circle):
                shape, center = f.Sphere(obs.radius), obs.center
            else:
                shape = f.Box(obs.xmax-obs.xmin, obs.ymax-obs.ymin, 2.)
                center = [(obs.xmin+obs.xmax)/2, (obs.ymin+obs.ymax)/2]
            self.static.append((obs, f.CollisionObject(shape, f.Transform(np.r_[center, 0.]))))
        self.static_lo=np.array([[obs.xmin,obs.ymin] for obs,_ in self.static]).reshape(-1,2)
        self.static_hi=np.array([[obs.xmax,obs.ymax] for obs,_ in self.static]).reshape(-1,2)
        self.last_paths = None
        self.pair_cache = {}
        self.obstacle_cache = {}
        self.queries = self.boundary_resolutions = self.cache_hits = self.scans = 0
        self.query_seconds = 0.

    def _check_deadline(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("FCL collision scan exceeded end-to-end budget")

    def _capsule(self, a, b):
        f = self.fcl
        delta = b-a
        length = float(np.linalg.norm(delta))
        if length == 0.:
            return f.CollisionObject(f.Sphere(self.radius), f.Transform(np.r_[a, 0.]))
        x, y = delta/length
        # Columns are an orthonormal right-handed basis; z-axis follows motion.
        rotation = np.array([[-y, 0., x], [x, 0., y], [0., 1., 0.]])
        return f.CollisionObject(f.Capsule(self.radius, length),
                                 f.Transform(rotation, np.r_[(a+b)/2, 0.]))

    def _query(self, a, b, fixed, clearance):
        self._check_deadline()
        started = time.perf_counter()
        result = self.fcl.CollisionResult()
        self.fcl.collide(self._capsule(a, b), fixed, self.request, result)
        self.query_seconds += time.perf_counter()-started
        self.queries += 1
        hit = bool(result.is_collision)
        strict = clearance < -CONTACT_EPS
        if hit != strict:
            if abs(clearance) <= BOUNDARY_BAND:
                self.boundary_resolutions += 1
                return strict
            raise FCLDisagreement(f"FCL={hit}, exact planar clearance={clearance:.12g} m")
        return hit

    def pair_collision(self, a, b):
        """Conservative relative swept AABB screen; FCL narrow phase."""
        q = a-b
        lo = np.minimum(q[:-1], q[1:])
        hi = np.maximum(q[:-1], q[1:])
        # Closest point to origin of bounding AABB: lower bound on distance.
        bound = np.maximum(np.maximum(lo, -hi), 0.)
        threshold = 2*self.radius
        mask = np.flatnonzero(np.sum(bound*bound, axis=1) <= (threshold+BOUNDARY_BAND)**2)
        if not len(mask):
            return False
        # Independent analytic comparison is restricted to FCL candidates;
        # it does not screen actual penetration or replace FCL's narrow phase.
        d = synchronized_distances(a, b)
        for k in mask:
            if self._query(q[k], q[k+1], self.origin, float(d[k]-threshold)):
                return True
        return False

    def obstacle_collision(self, path):
        lo = np.minimum(path[:-1], path[1:])
        hi = np.maximum(path[:-1], path[1:])
        r = self.radius + BOUNDARY_BAND
        if not self.static:
            return False
        # Vectorized whole-path AABB pruning before per-obstacle/per-segment work.
        relevant=np.flatnonzero(np.all(path.max(axis=0)+r>=self.static_lo,axis=1)
                                &np.all(path.min(axis=0)-r<=self.static_hi,axis=1))
        for idx in relevant:
            obs, fixed=self.static[idx]
            self._check_deadline()
            mask = np.flatnonzero(np.all(hi >= [obs.xmin-r, obs.ymin-r], axis=1)
                                & np.all(lo <= [obs.xmax+r, obs.ymax+r], axis=1))
            if not len(mask):
                continue
            distances = swept_rect_distances(path, obs)
            for k in mask:
                if self._query(path[k], path[k+1], fixed, float(distances[k]-self.radius)):
                    return True
        return False

    def feasible(self, paths):
        """Only reuse results for byte-value-identical trajectories.
        A changed trajectory invalidates every incident pair and its static
        obstacle result. Cache never excludes new collision candidates.
        """
        self._check_deadline()
        self.scans += 1
        r = self.radius
        if (paths.ndim != 3 or paths.shape[0] == 0 or paths.shape[1] < 2
                or paths.shape[2] != 2 or not np.isfinite(paths).all()
                or not np.isfinite(r) or r <= 0):
            return False, set()
        if np.any(paths < r) or np.any(paths > np.asarray(self.env.bounds)-r):
            return False, set()
        if self.last_paths is None or self.last_paths.shape != paths.shape:
            changed = np.ones(len(paths), dtype=bool)
        else:
            changed = np.any(paths != self.last_paths, axis=(1,2))
        pair_cache = {}
        lo,hi=paths.min(axis=1),paths.max(axis=1)
        margin=2*r+BOUNDARY_BAND
        overlap=np.all((hi[:,None,:]+margin>=lo[None,:,:])&
                       (hi[None,:,:]+margin>=lo[:,None,:]),axis=-1)
        for i in range(len(paths)):
            self._check_deadline()
            for j in range(i+1, len(paths)):
                key = (i,j)
                if not (changed[i] or changed[j]) and key in self.pair_cache:
                    hit = self.pair_cache[key]
                    self.cache_hits += 1
                elif not overlap[i,j]:
                    hit = False
                else:
                    hit = self.pair_collision(paths[i], paths[j])
                pair_cache[key] = hit
        obstacles = {}
        for i, path in enumerate(paths):
            if not changed[i] and i in self.obstacle_cache:
                obstacles[i] = self.obstacle_cache[i]
                self.cache_hits += 1
            else:
                obstacles[i] = self.obstacle_collision(path)
        # Only commit fully completed scan; no state is reused after timeout
        # unless it came from a previously finished complete query.
        self.last_paths = paths.copy()
        self.pair_cache = pair_cache
        self.obstacle_cache = obstacles
        hits = {pair for pair, hit in pair_cache.items() if hit}
        return not hits and not any(obstacles.values()), hits

    def metrics(self):
        return dict(fcl_version=fcl_version(), fcl_queries=self.queries,
                    fcl_boundary_resolutions=self.boundary_resolutions,
                    fcl_cache_hits=self.cache_hits, fcl_scans=self.scans,
                    fcl_query_ms=self.query_seconds*1000)
