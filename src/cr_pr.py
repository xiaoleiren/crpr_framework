from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.collision import CollisionCache, swept_feasible
from src.config import CRPRConfig
from src.elite_manager import EliteManager, EliteMember
from src.environment import Environment
from src.geometry import compute_makespan, pairwise_sup_distance, time_align_paths, signed_rect_distance
from src.validation import validate_trajectory
from src.instances import instance_seed, sample_endpoints
import math
from src.kinematic import bidirectional_kinematic_projection
from src.objective import (
    compute_phi,
    LexicographicScore,
    local_conflict_contribution,
    global_score,
    lexicographically_better,
    select_target_agent,
    sum_of_costs,
)
from src.repair_operator import RepairResult, repair_l_beta
from src.rrt_star import RRTStar

logger = logging.getLogger(__name__)


@dataclass
class PropositionConditions:
    clearance_satisfied: bool
    step_bound_satisfied: bool
    epsilon_net: float
    diversity_diameter: float
    sampled_relink_clearance: float


class CRPR:
    def __init__(
        self,
        env: Environment,
        n_agents: int,
        cfg: CRPRConfig,
        seed: int = 0,
        instance_id: int | None = None,
        starts: np.ndarray | None = None,
        goals: np.ndarray | None = None,
    ) -> None:
        self.start_clock = time.perf_counter()
        self.deadline = self.start_clock + cfg.timeout_s
        self.env = env
        self.n_agents = n_agents
        self.cfg = cfg
        self.seed = seed
        self.instance_id = instance_id

        # Best-effort environment naming for experiment logging.
        self.env_name = getattr(env, "name", None)
        if self.env_name is None:
            self.env_name = env.__class__.__name__

        self.rng = np.random.default_rng(seed)
        self.instance_seed = instance_seed(env.name, n_agents, seed if instance_id is None else instance_id, cfg.map_profile)
        self.oracle = None
        if cfg.collision_backend == "fcl":
            from src.fcl_backend import FCLOracle
            self.oracle = FCLOracle(env,cfg.r_agent,self.deadline)
        if (starts is None) != (goals is None):
            raise ValueError("Supply both starts and goals")
        if starts is None:
            self.starts, self.goals = sample_endpoints(env,n_agents,cfg.r_agent,self.instance_seed,cfg.map_profile)
        else:
            self.starts, self.goals = np.asarray(starts, dtype=float).copy(), np.asarray(goals, dtype=float).copy()
            if any(a.shape != (n_agents, 2) or not np.isfinite(a).all() for a in (self.starts, self.goals)):
                raise ValueError("Invalid start/goal arrays")
        # Independent random streams: fixed geometry within each instance; separate solver seeds.

        init_start = time.perf_counter()
        polylines = self._plan_independent_paths()
        self.paths, self.arrival_times, self.t_max = time_align_paths(polylines, cfg.dt, cfg.v_max)
        self.initial_paths = self.paths.copy()
        # The planning model holds each initial arrival suffix fixed at its goal.
        self.goal_from = np.array([np.flatnonzero(np.linalg.norm(p-g,axis=1)>1e-9)[-1]+1
            if np.any(np.linalg.norm(p-g,axis=1)>1e-9) else 0 for p,g in zip(self.paths,self.goals)])
        self.initial_soc = sum_of_costs(self.initial_paths)
        self.initial_soc_lb = float(np.linalg.norm(self.starts-self.goals,axis=1).sum())
        self.rrt_ms = (time.perf_counter() - init_start) * 1000.0

        self.elites = [EliteManager(cfg.elite_max) for _ in range(n_agents)]
        self._initialize_elites()
        self.initialization_ms = (time.perf_counter()-self.start_clock)*1000
        self.events = []
        self.collision_cache = CollisionCache(active_pairs=set(), refresh_every=cfg.cache_refresh_every)

    def _plan_independent_paths(self) -> List[np.ndarray]:
        polylines: List[np.ndarray] = []
        for i in range(self.n_agents):
            planner = RRTStar(
                env=self.env,
                start=self.starts[i],
                goal=self.goals[i],
                agent_radius=self.cfg.r_agent,
                max_iter=self.cfg.rrt_max_iter,
                step_size=self.cfg.rrt_step_size,
                goal_bias=self.cfg.rrt_goal_bias,
                neighbor_radius=self.cfg.rrt_neighbor_radius,
                rng=self.rng,
                deadline=self.deadline,
                collision_oracle=self.oracle,
            )
            polylines.append(planner.plan())
        return polylines

    def _initialize_elites(self):
        # Populate reference sets lazily on first target selection. This keeps
        # the same archive capacity/noise scheme and charges all work to e2e.
        for i in range(self.n_agents):
            self.elites[i].members.append(EliteMember(self.paths[i].copy(),LexicographicScore(0.,0.)))

    def _populate_target_archive(self,i):
        if len(self.elites[i])>1:
            return
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,i,71]))
        for _ in range(self.cfg.elite_max-1):
            if time.perf_counter()>=self.deadline:
                return
            noisy=self.initial_paths[i].copy()
            noisy[1:-1]+=rng.normal(0.,self.cfg.init_noise_sigma,size=noisy[1:-1].shape)
            projected=bidirectional_kinematic_projection(noisy,self.starts[i],self.goals[i],self.cfg)
            projected[self.goal_from[i]:]=self.goals[i]
            # Score computed in current context at replacement, not cached.
            self.elites[i].members.append(EliteMember(projected,LexicographicScore(0.,0.)))

    def _minimum_waypoint_clearance(self, path: np.ndarray) -> float:
        clearance = np.inf
        for point in path:
            if self.env.obstacles:
                obs_clearance = min(
                    float(signed_rect_distance(point,rect)) - self.cfg.r_agent
                    for rect in self.env.obstacles
                )
            else:
                obs_clearance = np.inf

            boundary_clearance = self.env.boundary_clearance(point) - self.cfg.r_agent
            clearance = min(clearance, obs_clearance, boundary_clearance)

        return float(clearance)

    def _estimate_relink_segment_clearance(
        self,
        init_path: np.ndarray,
        guide_path: np.ndarray,
        cutoff: float | None = None,
    ) -> float:
        """
        Paper-aligned heuristic:
        sample the relinking segment over alpha = 0, Δα, ..., 1,
        then measure the minimum waypoint/body-clearance over that sampled set.
        This is a cheap heuristic, not the exact theorem-side δ_clear test.
        In cutoff mode only the threshold predicate is needed: a failing
        witness is returned immediately, otherwise the cutoff is a lower bound.
        """
        min_clearance = np.inf
        for alpha in self._alpha_schedule():
            if time.perf_counter() >= self.deadline:
                return -np.inf
            candidate = (1-alpha)*init_path+alpha*guide_path
            boundary = np.min(np.minimum(candidate,np.asarray(self.env.bounds)-candidate))-self.cfg.r_agent
            if cutoff is not None:
                if boundary < cutoff:
                    return float(boundary)
                margin = self.cfg.r_agent+cutoff
                lo,hi=candidate.min(axis=0)-margin,candidate.max(axis=0)+margin
                relevant=[r for r in self.env.obstacles if
                          hi[0]>=r.xmin and hi[1]>=r.ymin and lo[0]<=r.xmax and lo[1]<=r.ymax]
            else:
                relevant=self.env.obstacles
            obstacle = min((signed_rect_distance(candidate,r).min()-self.cfg.r_agent for r in relevant),default=np.inf)
            min_clearance=min(min_clearance,boundary,obstacle)
            # For the runtime skip predicate, a witnessed failure suffices.
            # The public diagnostic without cutoff still evaluates the full sweep.
            if cutoff is not None and min_clearance < cutoff:
                return float(min_clearance)
        return float(min_clearance if cutoff is None else min(min_clearance,cutoff))

    def proposition_condition_summary(self, init_path: np.ndarray, guide_path: np.ndarray) -> PropositionConditions:
        diversity_diameter = pairwise_sup_distance(init_path, guide_path)
        epsilon_net = self.cfg.delta_alpha * diversity_diameter / 2

        sampled_relink_clearance = self._estimate_relink_segment_clearance(init_path, guide_path)
        # Sampling geometry only; no convergence or Lipschitz guarantee.
        clearance_satisfied = sampled_relink_clearance > epsilon_net
        step_bound_satisfied = False  # legacy field; no theorem asserted
        return PropositionConditions(
            clearance_satisfied=clearance_satisfied,
            step_bound_satisfied=step_bound_satisfied,
            epsilon_net=epsilon_net,
            diversity_diameter=diversity_diameter,
            sampled_relink_clearance=sampled_relink_clearance,
        )

    def _alpha_schedule(self) -> np.ndarray:
        if self.cfg.ablation in {"random_single","subset_repair"}:
            return np.array([0.0])
        if self.cfg.ablation == "no_relink":
            return np.array([0.0, 1.0], dtype=float)
        n_steps = int(math.ceil(1.0 / self.cfg.delta_alpha))
        return np.linspace(0.0, 1.0, n_steps + 1)

    def _try_candidate(self, target: int, candidate: np.ndarray, current_phi=None) -> Tuple[bool, RepairResult | None]:
        if self.cfg.ablation == "no_repair":
            trial = self.paths.copy()
            trial[target] = candidate
            feasible, colliding_pairs = swept_feasible(
                trial,
                self.env,
                self.cfg.r_agent,
                self.collision_cache,
                oracle=self.oracle,
            )
            self.collision_cache.active_pairs = colliding_pairs
            # Same lexicographic acceptance as Full; do not make No-Repair
            # artificially require an entire joint solution in one update.
            return True, RepairResult(trajectory=candidate,feasible=feasible,passes_used=0,phi_history=[])


        repair = repair_l_beta(
            candidate,
            self.paths,
            target,
            self.goals,
            self.env,
            self.cfg,
            cache=self.collision_cache,
            oracle=self.oracle,
            deadline=self.deadline,
            goal_from=int(self.goal_from[target]),
            base_phi=current_phi,
        )
        if repair.trajectory is None:
            return False, repair
        return True, repair

    def run(self) -> Dict[str, float | int | bool | str | None]:
        backend_start = time.perf_counter()
        accepted_candidates = 0
        accepted_passes: List[int] = []
        candidate_count = 0
        outer_iterations = 0
        relink_skips = 0
        fallback_attempts = 0
        self.candidate_count = self.relink_skips = self.fallback_attempts = 0

        current_score = global_score(self.paths, self.env, self.cfg.r_agent, self.cfg.dt)
        feasible, colliding_pairs = swept_feasible(
            self.paths,
            self.env,
            self.cfg.r_agent,
            self.collision_cache,
            oracle=self.oracle,
        )
        self.collision_cache.active_pairs = colliding_pairs
        self.initial_geometry_ok = bool(feasible)
        self.initial_colliding_pairs = len(colliding_pairs)

        while not feasible and time.perf_counter() < self.deadline:
            outer_iterations += 1
            self.collision_cache.step()

            target = select_target_agent(self.paths, self.env, self.cfg.r_agent, self.cfg.dt,
                **({"goal_from":self.goal_from} if self.cfg.active_target_selection else {}))
            if time.perf_counter() >= self.deadline or not len(self.elites[target]):
                break
            if self.cfg.ablation == "subset_repair":
                # Small conflict-neighbourhood local repair control, not MAPF-LNS2.
                # Alternate members of the currently colliding target's neighbourhood.
                neighbours = sorted({b if a==target else a for a,b in colliding_pairs if target in (a,b)})
                if neighbours and outer_iterations % 2 == 0:
                    target=int(self.rng.choice(neighbours))
                init_path=guide_path=self.paths[target].copy()
                clearance=None
            else:
                self._populate_target_archive(target)
                init_path, guide_path = self.elites[target].diverse_pair()
                clearance = self._estimate_relink_segment_clearance(
                    init_path,guide_path,cutoff=self.cfg.min_clearance_skip)
                if time.perf_counter() >= self.deadline:
                    break

            # v39 default skips; optional follow-up policy repairs incumbent once.
            fallback = False
            if clearance is not None and clearance < self.cfg.min_clearance_skip:
                logger.debug(
                    "Skipping elite pair for agent %d because sampled relinking clearance %.6f < %.6f.",
                    target,
                    clearance,
                    self.cfg.min_clearance_skip,
                )
                relink_skips += 1
                self.relink_skips = relink_skips
                if not self.cfg.relink_fallback:
                    continue
                # This is an explicitly new algorithmic policy, not v39's
                # no-fallback heuristic. The normal lexicographic and FCL gates
                # remain in force, and exactly one candidate is tried.
                fallback = True
                fallback_attempts += 1
                self.fallback_attempts = fallback_attempts
                init_path=guide_path=self.paths[target].copy()

            improved_this_round = False
            for alpha in ([0.] if fallback else self._alpha_schedule()):
                if time.perf_counter() >= self.deadline:
                    break
                candidate_count += 1
                self.candidate_count = candidate_count
                candidate = (1.0 - alpha) * init_path + alpha * guide_path
                if not fallback and self.cfg.ablation in {"random_matched", "random_single"}:
                    candidate = self.paths[target].copy()
                    noise = guide_path-init_path
                    dirs = self.rng.normal(size=noise.shape)
                    norms = np.maximum(np.linalg.norm(dirs,axis=1,keepdims=True),1e-12)
                    candidate[1:-1] += (dirs/norms*np.linalg.norm(noise,axis=1,keepdims=True)*self.rng.random((len(noise),1)))[1:-1]

                candidate[self.goal_from[target]:]=self.goals[target]
                ok, repair = self._try_candidate(target, candidate, current_score.phi)
                event = dict(outer_iter=outer_iterations,target=int(target),fallback=bool(fallback),candidate_index=candidate_count,alpha=float(alpha),repair_passes=repair.passes_used if repair else 0,phi_incumbent_before=current_score.phi,accepted=False,elapsed_ms=(time.perf_counter()-self.start_clock)*1000)
                self.events.append(event)
                if not ok or repair is None or repair.trajectory is None:
                    continue

                new_path = repair.trajectory
                trial = self.paths.copy()
                trial[target] = new_path
                old_local = local_conflict_contribution(self.paths,target,self.env,self.cfg.r_agent,self.cfg.dt)
                new_local = local_conflict_contribution(trial,target,self.env,self.cfg.r_agent,self.cfg.dt)
                trial_score = LexicographicScore(max(0.,current_score.phi-old_local+new_local),
                     current_score.soc-sum_of_costs(self.paths[target])+sum_of_costs(new_path))

                event["phi_candidate"] = trial_score.phi
                if lexicographically_better(trial_score, current_score):
                    event["accepted"] = True
                    self.paths = trial
                    current_score = trial_score
                    accepted_candidates += 1
                    accepted_passes.append(repair.passes_used)
                    improved_this_round = True

                    feasible, colliding_pairs = swept_feasible(
                        self.paths,
                        self.env,
                        self.cfg.r_agent,
                        self.collision_cache,
                        oracle=self.oracle,
                    )
                    self.collision_cache.active_pairs = colliding_pairs

                    if self.cfg.ablation != "subset_repair":
                        self.elites[target].insert(
                            new_path, target, self.paths, self.env, self.cfg.r_agent, self.cfg.dt
                        )

                    if feasible:
                        break
                else:
                    if self.cfg.ablation != "subset_repair":
                        self.elites[target].insert(
                            new_path, target, self.paths, self.env, self.cfg.r_agent, self.cfg.dt
                        )

            if not improved_this_round:
                feasible, colliding_pairs = swept_feasible(
                    self.paths,
                    self.env,
                    self.cfg.r_agent,
                    self.collision_cache,
                    oracle=self.oracle,
                )
                self.collision_cache.active_pairs = colliding_pairs

        validation_start = time.perf_counter()
        validation = validate_trajectory(self.paths,self.starts,self.goals,self.env,self.cfg)
        suffix_error=max(float(np.linalg.norm(p[k:]-g,axis=1).max(initial=0))
                         for p,g,k in zip(self.paths,self.goals,self.goal_from))
        validation["max_goal_suffix_error_m"]=suffix_error
        validation["endpoint_ok"]=validation["endpoint_ok"] and suffix_error<=1e-9
        validation_ms = (time.perf_counter()-validation_start)*1000
        backend_ms = (time.perf_counter() - backend_start) * 1000.0
        total_soc = sum_of_costs(self.paths)
        makespan = compute_makespan(self.paths, self.goals, self.cfg.dt)
        elapsed_ms = (time.perf_counter()-self.start_clock)*1000
        success = bool(feasible and validation["geometry_ok"] and validation["endpoint_ok"] and elapsed_ms <= self.cfg.timeout_s*1000)

        return {
            "method": "CR-PR",
            "env_name": self.env_name,
            "instance_id": self.instance_id,
            "success": success,
            "strict_success": success and validation["kinematic_ok"],
            "native_geometry_ok": bool(feasible),
            "initial_geometry_ok": self.initial_geometry_ok,
            "initial_colliding_pairs": self.initial_colliding_pairs,
            "collision_backend": self.cfg.collision_backend,
            "map_profile": self.cfg.map_profile,
            **(self.oracle.metrics() if self.oracle else {}),
            "status": "success" if success else ("timeout" if elapsed_ms > self.cfg.timeout_s*1000 else "invalid"),
            "instance_seed": self.instance_seed,
            "ablation": self.cfg.ablation,
            "warm_start_soc": self.initial_soc,
            "straight_line_soc_lb": self.initial_soc_lb,
            "validation_ms": validation_ms,
            "rrt_ms": self.rrt_ms,
            **validation,
            "t_init_ms": float(self.initialization_ms),
            "t_res_ms": float(backend_ms),
            "t_e2e_ms": float(elapsed_ms),
            "phi": float(current_score.phi),
            "soc": float(total_soc),
            "soc_ratio": float(total_soc / max(self.initial_soc_lb, 1e-9)),
            "makespan": float(makespan),
            "n_agents": int(self.n_agents),
            "seed": int(self.seed),
            "accepted_candidates": int(accepted_candidates),
            "candidate_count": int(candidate_count),
            "mean_repair_passes": float(np.mean(accepted_passes)) if accepted_passes else 0.0,
            "outer_iterations": int(outer_iterations),
            "relink_skips": int(relink_skips),
            "fallback_attempts": int(fallback_attempts),
            "relink_fallback": self.cfg.relink_fallback,
            "unique_targets": len({e["target"] for e in self.events}),
            "repair_passes_all": sum(e["repair_passes"] for e in self.events),
        }