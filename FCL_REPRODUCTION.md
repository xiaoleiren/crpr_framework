# FCL reconstruction of the v39 collision backend (2026-12-27)

> Historical revision note. For the latest V41 integration, see [V41_REVISION.md](V41_REVISION.md), [NATIVE_BASELINES.md](NATIVE_BASELINES.md) and the V41 diagnostic results. Prior counts and limitations below describe earlier versions.

This is a new, independently implemented backend integrated into the SWEVO v2
revision framework, not recovery of the original v39 executable, original
anonymous artifact, or original raw logs. The historical numbers in the
manuscript are reference claims only. Do not substitute pilot results for
formal manuscript estimates.

## Install and run

```sh
python -m pip install -r requirements-fcl.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
python -m scripts.fcl_reproduction run --profile smoke --save-trajectories
python -m scripts.fcl_reproduction run --profile pilot
# Formal reconstruction: 3 maps x 4 sizes x 20 instances x 20 seeds = 4800
# independent FCL trials; do not launch until the pilot gate is satisfied.
python -m scripts.fcl_reproduction run --profile full --backends fcl
```

The default `config.yaml` remains the previous analytic implementation.
Use `config_v39_fcl.yaml` to explicitly select native FCL and the reconstructed
map profile. The isolated runner uses the configured v39 parameters, the fixed
5 s end-to-end deadline, and pins BLAS/OpenMP thread-count environment variables
to one before launching each worker. The full reproduction is computationally
expensive; 4800 trials x 5 s alone is 6.7 hours, excluding setup and overrun.
To compare both backends on the same instances, pass `--backends analytic,fcl`.
The pilot deliberately uses separate instance IDs (10000) and two seeds
(0, 1); it is a diagnostic—not a statistical reproduction.

Every run emits an immutable protocol (map/config/source hash, version,
hardware, instance hashes and seed IDs), per-trial JSON rows, a raw CSV, and a
comparison CSV. The same protocol resumes completed trials. Trial processes
run sequentially with counterbalanced backend order. Success-only means are
blank if there are no successes; unsuccessful runs are not omitted from the
success rate. If a trial exceeds its outer watchdog, the unknown solver runtime
is not fabricated. Optional trajectory artifacts store the geometry and warm
start; they are excluded from version control by default.

## Implementation

* `src/fcl_backend.py` loads the pinned `python-fcl==0.7.0.8` binding only
  when explicitly selected (missing FCL stops execution rather than silently
  switching backends). The installed Linux wheel links the native FCL 0.7.0
  shared library. FCL uses its compiled narrow-phase collision routines.
* A translating spherical surrogate for a planar disc sweeps a capsule.
  For two moving discs, construct that capsule from the relative endpoints
  and check it against a stationary sphere: both agents share a single
  interpolation parameter. Independent segment sweeps would incorrectly
  declare collisions when two paths cross at different times.
* For static rectangular obstacles, the capsule is tested against a
  z-extruded box. For cylindrical obstacles, a sphere at z=0 gives exactly
  the same collision predicate for these planar translating discs. This is
  a swept-volume construction using FCL's static shape collision query, not
  FCL's general continuousCollide API / rotating rigid-body CCD.
* Relative swept AABBs are conservative broadphase filters. Cache reuse is
  restricted to unchanged trajectories (all incident pairs are invalidated
  when a path changes), so no stale pair is allowed to certify feasibility.
  The old v39 interval-based cache can miss new pairs; we intentionally do
  not reproduce that soundness gap.
* To implement the strict interior-overlap convention (exact tangency
  allowed), compare each actual FCL candidate query with independent planar
  distance. A disagreement within 2 micrometres is resolved by the planar
  criterion with the existing 1e-12 m penetration threshold; count these
  resolutions. A larger disagreement raises an explicit oracle error.
  This is intentionally a guarded FCL implementation, not unqualified
  reliance on FCL's floating-point contact classification.
* FCL is wired into RRT* obstacle edge checks, candidate and repair-pass
  swept checks, and the final incumbent feasibility gate. A success also
  requires independent exhaustive geometry validation, endpoint/goal-suffix
  agreement and a valid elapsed-time budget. Strict finite-difference
  kinematic feasibility is reported independently.
* `fcl_queries` counts real narrow-phase calls across front-end and backend;
  `fcl_query_ms` includes creating capsule objects and FCL calls, not full
  scan or analytic validation costs. The fields are not the v39
  cache-amortised candidate runtime diagnostic.

## v39 mapping and intentional differences

| Item | v39 description | Reconstruction |
|---|---|---|
| Geometry, timing grid | planar discs, r=0.3 m, dt=0.01 s, piecewise linear | same; compiled FCL capsule model |
| Main control parameters | alpha=0.01, K=10, beta=0.5, dmax=0.05 m, elite cap 15 | same, config_v39_fcl.yaml |
| RRT* | 1000 iterations, step=0.75 m, bias=0.1, neighbour radius=1.5 m | same parameter values; repository RRT* implementation |
| Maps | Narrow 20x5 (1.2 m chokes); Office 50x50 (40 cylinders, radius 0.3–0.8 m); Warehouse 30x20, six 1.5 m aisles | approximate reconstructed coordinates: existing Narrow; seeded office grid with circular obstacles; six 1.5 m longitudinal aisles and connecting end cross-aisles. Original coordinates unavailable |
| Corpus | generator seed 42; fixed independent groups; starts/starts and goals/goals at least 2r apart | deterministic per-group/instance SeedSequence derived from 42; same separation, no extra own-goal minimum in this profile; original RNG stream and instance files unavailable |
| Solver RNG | legacy numpy.random.seed(s) | repository Generator/SeedSequence; original stochastic sequences unavailable |
| Objective and search | waypoint-only unnormalised Phi, active-phase scheduling, smooth neighbour repulsion, eager elite set initialization | preserved v2: swept-augmented time-weighted Phi, current target scheduling, penetration-weighted repulsion, lazy elite initialization, endpoint-preserving projection and independent validation. Not an exact implementation of v39's pseudocode |
| Sparse checking | spatial hash and cache refresh every 10 outer iterations | conservative relative-AABB screening; exact changed-path invalidation; no deliberately stale pair approximation |
| Timing | original i7-12700K / Ubuntu 22.04 / Python 3.10, single thread, 5 s | current recorded hardware/Python and same deadline; runtime is not hardware-normalised |
| Formal protocol | 20 instances x 20 seeds x 12 cells | available full profile (4800 FCL runs); new pilot only |
| Baselines | CBS/ECBS/K-CBS/BRKGA/GSA | not reproduced by this patch; analytic mode is a paired backend control, not a SOTA baseline |

The earlier v2 revision gate is preserved. This work does not establish that
the v39 claims are reproducible. If the pilot shows a material discrepancy,
retain the historical references and new evidence separately, identify the
cause, run a newly registered formal experiment only after the pilot passes,
and update all dependent numerical tables/plots/statistics together.

## Frozen geometry adapter contract

Existing rectangle-only NPZ instances retain their original hash algorithm.
New circular obstacles are stored separately as optional `circles`
(N x 3 = cx, cy, radius); the array participates in the instance hash. External
adapter developers **must** consume both rectangles and circles if present
and validate the complete continuous geometry. The provided local
priority-delay adapter is updated to load circles; any third-party adapter
not supporting them must not be treated as a matched v39 experiment.

## Follow-up engineering variant

The initial [actual pilot](results/fcl_reconstruction_initial/REPORT.md)
failed the pilot gate. Instead of changing the threshold or hiding timeouts,
the subsequent engineering revision vectorizes equivalent arc-length
resampling and brute-force RRT* neighbour distances, uses conservative
whole-path bounding-box pruning for FCL and obstacle surrogate calculations,
and short-circuits the relinking clearance screen on a proven failure.
The public full-minimum clearance diagnostic remains available. These
optimizations retain the swept-geometry and strict endpoint acceptance rules.

In addition, the explicitly opt-in `relink_fallback: true` policy in
`config_fcl_followup.yaml` attempts one incumbent-path repair when the
selected elite pair is rejected by the clearance screen. This differs from
v39's no-fallback algorithm. It is not included by default, is logged with
the number of skips/fallback attempts, and is evaluated under a different
source fingerprint. It does not relax any collision, goal, or time-budget
check. Run it separately:

```sh
python -m scripts.fcl_reproduction run --config config_fcl_followup.yaml \
  --profile pilot --backends fcl --output outputs/fcl_followup
```

This follow-up is a combined engineering ablation, not an isolated causal
effect of FCL or the fallback alone. The exact same 12 pilot instance hashes
and seeds are used; each attempt retains its observed timing and failure
status. The protocol and new results are separately stored under
`results/fcl_reconstruction_followup/`. The initial raw pilot is preserved
unchanged in the parent commit. The default v39 reconstruction config keeps
`relink_fallback` disabled.
