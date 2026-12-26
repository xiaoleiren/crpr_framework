# V41: method and manuscript alignment (internal scientific gate)

The revised **implementation** is not numerically equivalent to the v39
experiment artifact. v40's review PDF explicitly retains historical v39
numbers. Do not paste those numbers, conditional latency claims, convergence
figures or old profiling percentages into a new-results section. This document
provides replacement specifications for v40's Methodology / Experimental Setup,
rather than claiming that a submission-ready manuscript has been produced.

## R1.1: signed geometry, units and exact objective

Use closed rectangular obstacles and true circular obstacles. For a disc
of radius r, signed obstacle distance d_o is negative inside, positive outside.
Let c(t)=min of four distances to the walls; let [x]_+=max(x,0).
With M timestamps, dt in seconds, the implemented augmented surrogate is

```tex
\Phi(P)=\Delta t\left[
  \sum_{i<j}\left(\sum_{k=0}^{M-1}[2r-\|p_i^k-p_j^k\|]_+
   +\sum_{k=0}^{M-2}[2r-D_{ij}^k]_+\right)
  +\sum_i\left(\sum_{k=0}^{M-1}[r-c(p_i^k)]_+
   +\sum_{k=0}^{M-1}[r-\min_o d_o(p_i^k)]_+
   +\sum_{k=0}^{M-2}[r-\min_o D_{io}^k]_+\right)\right].
```

Here D_ij^k=min_{tau in [0,1]} ||(1-tau)(p_i^k-p_j^k)+
tau(p_i^{k+1}-p_j^{k+1})|| is synchronized relative-motion minimum
distance (not distance between independently swept trajectories). D_io^k is
the minimum distance from segment to the closed obstacle (zero inside).
Empty obstacle terms vanish. This deliberately weights both waypoint and
interval penetration by dt. Phi has units m*s; it is a surrogate, not
an exact time integral. Global incumbent score is lexicographic (Phi, arc
length SoC [m]); local contribution includes all incident pair terms once
and the target's own obstacle/boundary terms, so delta-update is consistent.

Replace v40 Problem Formulation eqs. (phi_agent, obs_pen, Phi) and all
waypoint-only references accordingly. Signed distance detects interior
penetration; obstacle escape is the closest exterior boundary outward normal
(or deterministic direction at a tie/centre). The old score and v41 score
must not be pooled. Goal padding is fixed at initial arrival; collision
checking and global acceptance include the **entire horizon**, even if
target selection is limited to an editable prefix.

For the smoothed repair field actually used by config_v41.yaml, with
sigma_s=epsilon=0.001 m, the dimensionless components at each waypoint are:
- for j != u with distance d<2r and d>0, (p_u-p_j)/(d+sigma_s);
- at exact coincidence, deterministic opposite +/-x direction by index;
- each obstacle with d_o<r contributes its outward unit normal;
- each wall with centre clearance c_w<r contributes
  [r-c_w]_+/(r+sigma_s) times its inward unit normal.

The repulsive update is beta*d_max*F/max(1,||F||), beta dimensionless,
d_max=0.05 m, beta=0.5; maximum **repulsive** displacement =0.025 m,
not a bound on projection-induced motion. Field is heuristic, not a gradient
of a differentiable global potential. Obstacle repulsion is finite in the
contact region to avoid asymptotic tiny steps; this differs from v40's
penetration-normalized obstacle factor. Twelve batched projection steps
each have maximum min(r/2,0.1 m), signed escape and bound clipping.
Velocity and acceleration clipping use distinct physical units and separate
limits; the numerical denominator guards apply in their respective units.
Endpoint/suffix re-anchoring and heuristic kinematic projection can
reintroduce violations. State this explicitly.

## Search policy

Preserved: independent per-agent RRT*, fixed arc-length time alignment,
diverse elite archive, first-improvement directional interpolation,
one-target local repair, lexicographic acceptance, and first-feasible
termination. Implementation-specific details for v41:
- Candidate B's active target selection sums the target's obstacle and pair terms
  over its motion prefix ending at goal_from (including the last arrival
  waypoint and incoming interval); an entirely frozen goal contributes zero
  to its own target selection. The global score remains full horizon.
- Candidate B retains the best local (Phi contribution, arc length) repair
  pass and stops on local zero conflict even when other agents still conflict.
  This does not declare joint feasibility: accepted updates and termination
  still use the full independent FCL/geometry gate. Candidate A used the last
  pass and full-horizon target selection.
- Lazily populate the chosen target archive; do not claim all elite candidates
  are eagerly generated for all agents before search.
- The clearance screen uses sampled waypoint signed distance to workspace
  and obstacles. If threshold fails, the configured fallback attempts exactly
  one local repair of the incumbent; does not search a certified free
  relinking segment or imply convergence. Report fallback frequency.
- Diversity pair is maximum sup-distance with deterministic archive ordering.
  Archive replacement at capacity requires higher mean diversity AND a
  no-worse current-context local score. The historical v40 special-case
  replacement for zero conflict is not present; revise EliteInsert pseudocode.
- Candidate update can improve Phi even if the full joint case is still
  infeasible; candidate insertion need not imply incumbent acceptance.
- Random-Matched shares candidate schedule, screen, repair, wall budget and
  warm-start stream, but uses random directions with displacement magnitude
  derived from elite difference. Counts can differ under a common cutoff;
  record actual candidates. Subset-Repair is a continuous local-repair
  control switching between a conflicted target and an incident neighbor,
  not an original LNS2 implementation and not a globally replanning baseline.
- Do not claim individual effects of elite diversity, guide orientation or
  fixed-horizon feasibility absent corresponding evidence.

## R1.2--R1.4: independent verification, FCL specifics, and timing

Actual FCL via python-fcl 0.7.0.8 (libfcl 0.7.0). Equal-radius planar discs
translate at fixed z=0. FCL capsule/sphere relative-motion swept queries are
used for pairs; capsules versus boxes/spheres for static rectangles/circles.
Conservative AABB screening, cached results only for identical trajectory
pairs, invalidation for any changed path. Touching allowed; penetration is
not. The exact analytic metric resolves only a 2 micrometre boundary band
of FCL/analytic disagreements; larger differences fail explicitly.
The independent final validation screens all pairs by conservative whole-path AABBs, then checks all potentially interacting pairs at synchronized time and
checks static obstacles (batch exact distance with scalar near-contact cross-check) and workspace, starts, goals, and finite-difference
v/a. It is not a physical continuous-acceleration certificate.
No original v39 binaries or raw corpus were supplied; geometry was
reconstructed from descriptions. The old broadphase performance analysis
and primitive query latencies are historical, not validated V41 figures.

Success = geometric and endpoint compliant within 5 s end-to-end (including
process startup, path generation/representation, solver and validation).
Strict success additionally satisfies sampled v/a inequalities. Report
percentage of violating runs, agents and samples, max/median/P95 residual
speed and acceleration in physical units, endpoint residuals, and goal
suffix error where applicable. Count timeouts, initialization failures,
native failure, and invalid paths rather than drop them. Native
optimizer costs and common realized arc length/makespan are distinct.
End-to-end means use equal scope; backend-only CR-PR timing must not be
compared to whole-path external timing as algorithmic superiority.
The warm start can be geometrically feasible already; distinguish this
from an initially conflicting path repaired successfully.

## R1.5 and R2.1--R2.3: experiments

See NATIVE_BASELINES.md. Two distinct paired task domains are required:
continuous exact endpoints for CR-PR, CCBS, subset-repair; physically safe
shared lattice endpoints for comparing to the five grid/LNS baselines.
Native algorithm success, converted physical geometric success and strict
success differ. For ISS use the fixed published pretrained candidate-ranking
model, actually run inference and search, and describe OOD transfer and cost.
Prefer the original author implementations, with disclosed integration
corrections, and report all attempted instances. No claim of superiority
based on smoke tests, a single selected density, or native successes alone.
Full, Random-Matched, No-Repair and Subset-Repair isolate the key claimed
mechanisms under shared instances/seeds/budget, with Full reused from main
runs. Formal gate requires actual conflict-to-feasible evidence at realistic
density and complete pilot data; no fabricated/borrowed v39 numbers.

## R2.4 / AE: writing and disclosure

The AE explicitly requests an accurate AI contribution disclosure if AI was
used. Authors should identify the sections actually drafted/revised with
AI and the human-verified method/experiment contributions, verify all cited
claims and citations against primary sources, and approve the CRediT
statement. Do not conceal AI use, claim that text was written by a human
when it was not, or use AI-detection avoidance as an editing objective.
No private v40 manuscript or reviewer correspondence is published in this
code repository.
