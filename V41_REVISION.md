# V41 SWEVO engineering revision — 2026-12-27

**Scientific gate: NOT ready for a formal run or resubmission.** The code
integration and diagnostic infrastructure are verified, but realistic CR-PR
conflict-resolution performance has not reproduced the historical v39
reported 85–99.8% geometric success range. No 4,800-run experiment, 1,200-run
main experiment, or other formal profile was started.

## What changed

- Preserve the previous native compiled FCL reconstruction, independent
  validation, historical configurations, results and documented discrepancies.
- Add six pinned author-code native baselines and matching adapters. Real
  ISS pretrained LightGBM model verification, output fixes, contiguous 64-feature
  matrix, learned ranking diagnostic, cumulative wall-clock accounting.
  Fix CCBS hardcoded radius in collision checks and validate native asynchronous
  paths in addition to converted trajectories. MAPF-LNS2 actually performs
  timed improvement, not just initial solution generation.
- Add physically safe, exact-endpoint lattice corpus with rectangle/circle
  clearance, synchronized motion and topology-aware map-only offset; do not
  compare different domains as the same instances.
- Add V41 configured smoothed dimensionless repulsion and vectorized projection,
  editable-prefix target selection, best-pass local repair. Maintain original
  lexicographic global objective (waypoint plus swept, dt weighted) and FCL
  verification. See V41_METHOD_ALIGNMENT.md for the exact formulas; v40's
  waypoint-only objective, obstacle field, skip-only and archive pseudocode
  need changes to match code.
- Timed independent subprocess for CR-PR, common native adapters, verified
  binary/model/LightGBM hashes, process-group cleanup, atomic rows, explicit
  formal authorization, paired instance reporting. Batch independent
  collision validation retains exact segment tests and scalar threshold
  confirmation without the previous Python per-near-segment bottleneck.

## Evidence and limitations

See [diagnostic report](results/v41_diagnostics/REPORT.md) and
the raw rows/protocols in that directory. The preliminary A/B and intermediate
ISS runs are retained as engineering diagnostics; different source hashes and
timing scopes are recorded. Do not pool them, select only favorable cases, or
claim they are measurements of the final configuration. Public paths are
redacted to repository-relative paths; original local protocols, trajectories
and build logs are preserved in the separately delivered evidence bundle.

The necessary formal plan is 3,900 total initial attempts across all required
methods/arms, not 4,800 per method. The main method remains 1,200 runs. This is
a staged proposed design, not evidence of power. See NATIVE_BASELINES.md for
commands and gating. Do not start the 54-trial-per-arm expansion until
conflict-to-feasible performance on representative pilot cases is credible.
No independent original v39 raw logs/binary/exact map generator were present in
the supplied attachments. The recovered FCL backend from the previous revision
is a real compiled FCL implementation with planar-equivalent capsule primitives,
not verified original code from the historic experiment.

The author must approve the exact wording of the AI disclosure, confirm the
historic artifact if recoverable, and decide whether the paper's claim is
geometric collision resolution with reported dynamic residuals or full
kinematic feasibility. Strict feasibility was not achieved by the smoke
trajectories; do not relabel them as executable trajectories. If full strict
feasibility is a scientific requirement, a shared dynamic timing model is
needed and new results must be collected; do not fix only the external methods.

## Next gate (recommended, no extra formal runs in this revision)

1. Recover original experiment commit, raw trajectories, maps, wall-time
   definitions and environment if possible; otherwise new V41 evaluation only.
2. Diagnose fixed-horizon limitations, RRT initialization failures, candidate
   throughput and cause of high-density nonconvergence under absolute 5 s.
   Compare the same frozen paths and seeds, measuring initial conflict count,
   accepted candidates and resolution. Do not infer a speedup or mechanism
   from an already feasible warm start.
3. Confirm and freeze core algorithm, exact objective, goal padding/timing
   behavior, and native baseline parameter policy. Retest N20 before escalating
   to N50/100. High-density native failures are not evidence of CR-PR advantage.
4. Only after corrected realistic pilot passes, run the approved E1–E7
   experiment matrix; use independent instances, seeds as within-instance
   repetitions, paired uncertainty, residuals, and honest failure counts.
