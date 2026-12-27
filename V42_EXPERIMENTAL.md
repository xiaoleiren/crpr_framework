# V42 experimental P0 recovery (not a formal release)
Reference: V41 public main 359b47eda37b528c10c1c722032a2a1c7b430065,
tree 1b642b1a9f4097445fcda70ae5fe35c4981860b0. Original V39 experiment is lost.

## New result and limitation
The experimental motion planner uses a continuously embedded static visibility
roadmap (0.75 m sampling) with exact supplied endpoints, rest-to-rest
trapezoidal velocity profiles at each edge, 0.25 s departure/arrival bins,
and 0.01 s trajectory verification intervals. It uses weighted time-expanded
A* (weight 2, no optimality claim), reservations of previously planned robots,
a time-space broadphase, and conflict-guided priority repair. The subset
variant reuses all unaffected routes, removes a small blocking neighbourhood,
and plans the failed robot and removed routes (not original MAPF-LNS2).

This is NOT the prior CR-PR or a demonstration of path-relinking's
contribution. Treat it as a new repair mechanism and mandatory independent
control. A future memetic method must compare equal-budget greedy/priority
repair, subset repair, random restarts and genuinely directed path relinking
over meaningful schedule/route representations before claiming innovation.

Success requires strict finite-difference v/a, exact endpoints, full FCL,
and independent synchronized geometry validation inside the 5 s in-process
budget. Python startup, import and output serialization are not in the
diagnostic timer, and some concurrent development activity may affect times.
No formal experiment or statistical superiority claim. Route profiles are
rest-to-rest analytic functions; current final validation covers sampled
finite differences and piecewise linear swept paths, NOT yet a certificate
of continuous-profile acceleration and collision clearance. Use a physical
interpolation error bound and retain profile metadata to support the stronger
claim in a later release.

The original fixed per-agent initial-arrival constraints were tested on the
same new roadmap model. 59/60 agents have a shortest static rest-to-rest
roadmap duration above their original fixed arrival caps, even before
inter-agent collision. The restriction therefore invalidates this specific
model; it is NOT a proof that all continuous trajectories are impossible.
The relaxed shared trajectory horizon is 2*workspace diagonal/vmax + 10s,
not the same as the 5s solver wall budget. A density-horizon sensitivity
did not solve the remaining bottleneck cases. For formal comparisons freeze
one common arrival policy and report makespan, total length, strict validity
and end-to-end runtime including process startup.

## Run experimental code
From root (requires existing V41 prerequisites and scipy, g++):
```bash
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v42/kernel.cpp -o scripts/experimental/v42/kernel.so
PYTHONPATH=. python scripts/experimental/v42/roadmap_probe.py path/to/instance.npz
PYTHONPATH=. python scripts/experimental/v42/subset_probe.py path/to/instance.npz
```
Use `--bottleneck` for the optional priority-order diagnostic. These
experimental scripts are not integrated into the formal benchmark runner;
do not run the 1,200/4,800 trial profiles. Compiled library and output NPZs
are not tracked in Git. The optional config_v42_swept.yaml retains the V41
method but adds a pure-swept repulsion field and deferred global checks
during local ranking; the full FCL incumbent-acceptance and final gates
remain. Default V41 behavior remains (except exact, conservative accelerated
collision/validation computations). The opt-in mode has regression tests
but no claim of improved success rate.

## New code checks
- Time-block AABBs include segment endpoints, never omit a possible collision.
- Static obstacle computations operate only on exactly screened candidate
  segments; swept geometry and contact tolerance unchanged.
- The coarse relative chord test uses the bound 2*a_max*(block_duration)^2/8
  for discrete second-difference bounded trajectories, with numeric guard.
  Ambiguous cases fall back to exact fine-interval evaluation. Only generated
  bounded profiles may be supplied to the native reservation planner.
- Pure swept contact guidance uses barycentric interval minimum position and
  deterministic perpendicular in exact coincidence; outer FCL remains decisive.
- Regression tests: 112 passed. New experimental native planner is a
  research prototype; it needs more targeted native property/regression
  coverage and full benchmark integration before a V42 submission.

## Observed diagnostic successes (same old instances 11000)
- N20 Narrow, Office, Warehouse 3/3 all strict, plus 3/3 new N20 instances
  (12001, seed 0, same frozen generator). These are only six independent
  instances in total, not a success-rate estimate.
- Office N50: strict success 3.05s, Office N100: strict success 3.69s.
- Warehouse N50: strict success 1.23s with subset repair, after previous failures.
- Narrow N50 incomplete 39/50; Warehouse N100 incomplete 80/100. Neither is
  a success. Narrow N100 remains unsolved. Refined roadmap spacing and
  density-adjusted horizon did not resolve the tested hard cases.
- Earlier failed approaches and timeout rows are retained. Never merge
  them into a formal comparison or selectively suppress failures.

Evidence package includes original input hashes, raw JSONL, saved success
trajectories, profiling, source variants and pristine V41 validation
cross-checks. No GitHub main update was made for this experimental revision.
