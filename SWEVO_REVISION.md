# SWEVO resubmission experiment gate

> Historical revision note. For the latest V41 integration, see [V41_REVISION.md](V41_REVISION.md), [NATIVE_BASELINES.md](NATIVE_BASELINES.md) and the V41 diagnostic results. Prior counts and limitations below describe earlier versions.
Base: xiaoleiren/crpr_framework main d1fbe3e68ef9bbd0906db1212ca9b80aaec09d1c.
The current public repository is a NumPy implementation with rectangular maps.
Only N=2 result artifacts are present. It is not established that this was
the submitted v39 FCL implementation. The revision is a new implementation
variant, not a reproduction of the March experiments.

## What changed
- Signed rectangle distance (negative inside); outward normal at nearest face;
  dimensionless clearance-weighted agent, obstacle and wall fields, displacement
  beta*d_max*clip(field,1); exact coincident agents receive opposite deterministic directions.
- Synchronized linear disc motions, not asynchronous segment intersection.
  Expanded broadphase utility; feasibility scans all pairs (no stale cache exclusion).
  Final all-pairs validation additionally uses scalar rectangle reference checks.
  Touching allowed within 1e-12 m; no claim of generic rigid-body collision or dynamics.
- Surrogate retains historical PUBLIC CODE's dt-weighted waypoint + swept penalties
  (including wall margin, fixed double radius); manuscript Eq. 4 currently differs.
  This is not an implementation of v39/v40's waypoint-only equation. Choose
  and document one variant before publication; do not relabel old scores.
- Separate instance seed from solver seed, preserve goal separation on resampling,
  freeze initial-arrival goal suffix, Euclidean start-goal sum denominator, and
  final arrival time. Kinematic projection is heuristic; report violations rather
  than certify physical feasibility.
- Lazy per-target archive initialization, current-context archive score,
  synchronized penalty, vectorized geometry, incremental single-agent score,
  absolute deadline from constructor start; terminal independent validation included.
  Work may overshoot a cooperative deadline; late results never count as success.
  Use an external hard process limit if strict cancellation is necessary.
- For comparators, full, random_matched (same per-sweep alpha count and bounded
  displacement direction), random_single, no_repair (same partial incumbent
  acceptance), no_relink (two endpoint candidates, NOT v39's historical single
  Gaussian control), and subset_repair (small conflict-neighbourhood local repair
  without archive/relinking; NOT MAPF-LNS2). These controls test the current variant,
  and their exact candidate counts and wall clock must be reported.
- Validation and raw events/trajectories; strict_success includes finite-difference
  speed and acceleration, success is geometric + endpoint + deadline. Preserve
  every failed attempt. Use instance-clustered paired summary, not seed-level
  pseudoreplication. Unvalidated or missing data remain missing.

## Run gates (not manuscript data)
Install requirements in a Python environment and set thread counts before running.
From repository root:
```sh
python -m unittest discover -s tests -p test_revision_gate.py -v
pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.run_benchmark \
 --config config.yaml --envs Narrow --n-agents 20 --instances 1 --seeds 0 \
 --timeout-ms 5000 --save-trajectories --output-dir outputs/pilot --stem pilot
```
Do not launch the large grid unless the pilot demonstrates enough backend candidate
throughput and validation. On the execution environment, even N=20, Narrow, seed=0
timed out after about 5.1 s and only two evaluated candidates, with acceleration
residuals. This diagnoses current Python performance, not the paper's success rate.
Find the original FCL implementation (or develop/benchmark a validated compiled
backend) first. The full pytest suite now passes (75 tests); see TEST_REPORT.md. The final
N=2 smoke run also completed, but both methods violate acceleration limits.

## Minimal staged experiment matrix
1. P0: recover v39 original commit+logs, reconcile K-CBS N20, CBS N50 time,
   and paired denominators. Revalidate saved paths where available. Compare
   actual map geometry and sampling protocol to current repository; they differ.
2. P0: smoke 3 maps x N=20,50,100 x 3 independent instances x 2 seeds = 54 attempts
   per stochastic configuration; stop if repeated initialization timeouts,
   geometric disagreement or zero repair throughput. Test external baseline adapter
   on one shared small problem before running large inputs.
3. P0: full corrected CR-PR 3 maps x N=20,50,80,100 x 20 instances x 5 seeds
   =1,200 trials, not 4,800. Five seed repeats are a starting design, not a guarantee
   of power. If prespecified key paired interval remains too wide, add independent
   instances first; add seeds only when within-instance Monte Carlo noise dominates.
4. P0: CBSH2-RTC, EECBS, LaCAM, CCBS, MAPF-LNS2+identified learning variant
   3 maps x N=50,100 x 20 instances =120 each if deterministic; if random, 5 seeds
   (600). Include N20 smoke for solver sanity, and additional N20 comparison
   if both higher densities yield only failures. Graph-native and converted geometry
   separately; report roadmap/discretization, timing, and solution cost semantics.
   No published native baseline code included yet; external_baseline.py is a process+format
   adapter, NOT a solver. Actual solver wrappers must be implemented and validated
   against original authors' implementations and documented learning checkpoints.
5. P0: N50 across 3 maps x 20 instances x 5 seeds =300 per arm. Full reused from
   step 3; add random_matched, no_repair, subset_repair (900 additional trials).
   Compare fixed e2e budget AND actual candidate counts (not assumed equal). If
   directed advantage disappears at matched counts/budget, narrow mechanism claim.
6. P1: add random_single and no-diversity/FIFO only if arguing their independent
   causal effect. K-CBS/BRKGA/GSA old numbers only if raw logs/verifier correct,
   otherwise rerun N50 representative cells or withhold. Existing v39 sweeps
   and detailed traces are valuable but not necessary to repeat exhaustively.
   Optional: extra maps, robot hardware, 10/20 seeds, complete sensitivity grid,
   broadphase settings, additional density points.

## Example (only after gate passes)
```sh
python -m scripts.run_benchmark --config config.yaml --envs Narrow,Office,Warehouse \
 --n-agents 50 --instances 20 --seeds 0,1,2,3,4 --timeout-ms 5000 \
 --ablations full,random_matched,no_repair,subset_repair --save-trajectories \
 --output-dir outputs/revision/N50 --stem revision
python -m scripts.summarize_revision outputs/revision/N50/revision_raw_runs.csv \
 --out outputs/revision/N50/analysis
```
Do not overwrite the historical results directory; keep run manifests and logs.
The adapter runs a user-supplied native solver wrapper against raw starts/goals,
geometry, radius/time step, without giving it the CR-PR warm start. Its CLI is
`python -m scripts.external_baseline --instance CASE.npz --method EECBS --result RESULT.json -- python WRAPPER.py`.
The wrapper accepts --instance --output --seed --timeout-s and writes paths and
dt to NPZ; include conversion/roadmap/search inside timed process. Native solver
status and native cost must additionally be collected for the final paper.


## Frozen suite and local continuous comparator (2026-12-27)
- The independent instance corpus includes physical parameters and geometry in
  its SHA-256 identity. It exists even if a planner cannot initialize. Pilot
  instance IDs are disjoint from the formal set. Run rows are atomic and
  resumable; distinct protocol hashes isolate different code or configuration.
- The endpoint correction in the kinematic projector now falls back along
  the straight-segment direction if the requested horizon admits constant
  velocity. This is a substantive change; the final collision/kinematic checks
  remain mandatory, and old results may not be reused as new algorithm results.
- `priority_delay` is a genuine separate continuous-space baseline using
  independent RRT* routes and prioritized start-only waiting, with no archive,
  repair, or relinking. It is incomplete; it is NOT a published SOTA solver.
  Its Python process startup is included in its e2e measurement.
- Published native solvers (CBSH2-RTC, EECBS, LaCAM, CCBS and MAPF-LNS2 with
  learning) must still be sourced, pinned, installed and wrapped. Do not
  substitute the local comparator for these requested baselines. Raw Cartesian
  starts/goals cannot silently be snapped; document grid/roadmap representation,
  conversion, native objective, and endpoint/geometry failures.
- Cooperative timeout in CR-PR, subprocess timeout for external solvers;
  account for descendant process cleanup in native wrappers. A deterministic
  solver is run once per instance, not five times as pseudo-replicates.
- Frozen suite assumes sequential execution by one writer per protocol.
  On interruption, completed row files are reused and the CSV is regenerated
  when the run completes. Do not run two writers for the same protocol.
  Pin and record external binaries and wrapper hashes separately (the protocol
  hash includes their command strings, not their external bytes).

From repository root:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.revision_suite run --profile smoke --arms full --adapters experiments/adapters_local.json
python -m scripts.revision_suite prepare --profile pilot
python -m scripts.revision_suite run --profile pilot --arms full,random_matched,no_repair,subset_repair --adapters experiments/adapters_local.json
# Only after pilot and original source reconciliation:
python -m scripts.revision_suite run --profile full --arms full
python -m scripts.revision_suite run --profile ablation --arms random_matched,no_repair,subset_repair
python -m scripts.revision_suite run --profile external --arms none --adapters experiments/adapters_local.json
```

The full and ablation profiles share the same instance IDs/physical config;
reuse full N50 rows by instance ID, seed and instance hash. When the native
wrappers are available, replace the local adapter JSON with a separate file
containing the actual executable commands: each entry maps a solver name to
`{"command":[...],"deterministic":false}`. Record actual native cost, cost kind
and native success in the output NPZ if exposed. Do not present the smoke
output as a benchmark result.
