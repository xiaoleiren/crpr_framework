# Follow-up FCL engineering pilot (2026-12-27)

**Formal pilot gate still FAILS.** These are genuine new, small diagnostic
results, not a reconstruction of the old v39 raw corpus or a replacement for
the manuscript's formal tables. The follow-up combines exact-semantics
vectorization/pruning with an explicitly new incumbent-repair fallback; it
must not be interpreted as an isolated effect of FCL.

## Matched results

All 24 FCL trials use the same 12 frozen instance hashes and seeds as the
initial reconstruction. Both rounds use the 5 s end-to-end deadline.

| Metric | Initial FCL | Follow-up FCL |
|---|---:|---:|
| Geometric + endpoint successes within budget | 0/24 | 1/24 |
| Strict finite-difference kinematic successes | 0/24 | 0/24 |
| Timeouts | 23 | 21 |
| RRT initialization failures (not timeout) | 1 | 2 |
| Completed and hashed warm starts | 8 | 20 |
| Recorded candidate count | 0 | 14 |
| Recorded accepted candidates | 0 | 3 |
| Recorded skips/fallback attempts | not instrumented | 14 / 14 |
| Recorded FCL queries (rows with available counts) | 14,651 | 81,543 |
| Recorded FCL query time / count | 0.0734 ms | 0.0299 ms |
| Boundary resolutions | 0 | 0 |
| Explicit FCL disagreement failures | 0 | 0 |

Eight matched trials with both warm-start hashes available have exactly
identical warm-start hashes (8/8). For that paired subset, median initialization
time decreased from 2910.67 ms to 597.90 ms. This is a small, selected subset,
not a full runtime speedup claim. The instrumentation change records candidate
attempts before an abort; initial zero counts cannot exclude an unfinished
candidate whose event was never written. No candidate was accepted in the
initial round; three were accepted in the follow-up.

The single success: Office N=20, instance 10000, seed 1. Independent geometry
and endpoint validation passed, SoC ratio 1.084839, t_init=286.67 ms,
t_res=388.88 ms, t_e2e=681.26 ms. Initially FCL-feasible (zero colliding
pairs), therefore **not a demonstrated conflict-repair success**. Strict
kinematic feasibility failed (maximum acceleration excess 102.762 m/s²).
The second seed timed out, so this cell observed 1/2 versus v39's reported
99.5% across 400 trials. Every other cell observed 0/2; no successful-run
means are reported there.

The v39 85–99.8% historical success range cannot be reproduced by this pilot.
Even successful-run runtime is not comparable across the different hardware,
corpus, and implementation. Some failed runs overshoot the 5 s deadline during
coarse-grained operations (maximum observed 7707.05 ms); all are counted as
failures. The two Warehouse N80 runs failed RRT initialization on this
reconstructed geometry. Do not discard these or resample the cases.

## Mechanism evidence

- Smoke on Narrow N=2 seed 0: same warm-start hash and SoC ratio 1.0518799122
  as the initial FCL smoke, geometric/endpoint success in 24.31 ms E2E,
  13 real FCL calls; strict kinematics false. A single timing is not a speedup
  estimate.
- With optimized geometry code but fallback disabled on the same Narrow N20
  seed 0 case, warm-start SHA matched and 51 initial colliding pairs remained;
  62 repeated relinking skips, 0 candidate attempts, timeout at 5114.28 ms.
  This diagnoses the repeated rejection/no-progress mechanism.
- With fallback enabled in the unprofiled matched pilot row for that case:
  initialization 340.07 ms, 2 candidate attempts, 1 accepted improvement,
  ultimately timeout. This is progress, not full repair success.
- Separately profiled Narrow N20 seed 0 with fallback enabled. **Not a timing
  comparison:** cProfile overhead changes runtime; source and case match.
  Within the profiled 5.09 s trial, repair_l_beta consumed 2.36 s cumulative,
  including 2.05 s in _project_path and 2.03 s in project_point_feasible
  (1026 calls). RRT initialization consumed about 1.70 s. This identifies
  the Python per-waypoint obstacle projection as a concrete next optimization
  target; timings are nested, do not sum them. See profile_top30.txt.
- The measured follow-up per-query FCL cost is the same order as v39's stated
  <=0.05 ms primitive query, but counts include front-end and backend FCL
  object construction, exclude rows aborted during construction, and use a
  different host. It does not establish the manuscript's solver-level timing
  or cache-amortized candidate claim.

## Reproduction

See FCL_REPRODUCTION.md and the protocol JSON. Raw rows, per-cell summary,
matched FCL comparison, smoke, no-fallback diagnostic configuration/row,
and profiled diagnostic row/top-30 are included. The profiler binary and
local trajectory paths are not committed. For the no-fallback diagnostic,
invoke the trial command using the protocol-generated
Narrow_N20_i10000.npz and no_fallback_config.json, backend fcl, seed 0.
For the profiled diagnostic use the follow-up config JSON and
`python -m cProfile -o narrow20_fallback.prof -m scripts.fcl_reproduction trial ...`.
All 93 pytest tests passed (13 dependency deprecation warnings).

## Next gate

Before publishing new paper numbers, recover the original maps/logs/solver
if possible; otherwise clearly declare a new evaluation. Optimize the
repair projection and candidate search; reconcile the v39 waypoint-only
surrogate, active-phase selection, and smoothed repulsion with the v2
implementation as a new registered algorithm configuration (do not tune to
the old reported numbers). Demonstrate actual completed conflict repairs
on a separate pilot, quantify residual kinematic and endpoint errors, add
verified external baselines, then run the 4800-case formal protocol.
