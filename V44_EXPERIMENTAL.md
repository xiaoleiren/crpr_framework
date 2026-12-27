# V44 experimental checkpoint (not a formal release)
V43 is immutable. V44 main candidate is the V43 subset planner with an optimized
native reservation kernel, lightweight config loading, capacity-aware roadmap
sampling and a single terminal-cut computation. The original V39 data remain
historical/non-reproducible. No map, radius, acceleration/speed constraint,
trajectory horizon or exact endpoint changes. No GitHub main update.

## Build & reproduce
From the repo root (V43 checkpoint or V41 + combined V43 patch), apply
CRPR_V44_incremental.patch. Then:
```bash
python -m pip install -r requirements-fcl.txt
g++ -O3 -std=c++17 -shared -fPIC scripts/experimental/v43/kernel.cpp -o scripts/experimental/v43/kernel.so
g++ -O3 -std=c++17 -shared -fPIC scripts/experimental/v44/kernel.cpp -o scripts/experimental/v44/kernel.so
g++ -O3 -std=c++17 -shared -fPIC scripts/experimental/v44/macro.cpp -o scripts/experimental/v44/libmacro.so
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
python -m pytest -q
python scripts/experimental/v44/pilot.py --out outputs/v44/reproduction
```
Frozen pilot: six independent cases (new ID 14001) with one fixed seed each,
two treatments (V43/V44) and alternating execution order. Source and input
hashes preserved. External wall includes process launch, import, search, online
FCL + independent geometry/kinematics + conservative continuous-time
certificate, serialization and exit. An offline audit independently reconstructs
primitive trajectories and repeats validation; only a within-budget online
success can pass. Source hashes checked after the run.

## Algorithm exploration
- `solver.py`: optimize SIPP safe intervals by avoiding duplicate point/wait
  tests, extending through the stationary tail rather than scanning it, and
  recursively refining ambiguous swept blocks with the existing relative
  interpolation error bound. No safety margin relaxation. Avoid importing
  pandas/benchmark orchestration for solver configuration.
- `graph.py`: geometry-derived lane centers in parallel face gaps; when usable
  width supports two discs, two robust lane nodes are added, otherwise a
  single lane. Candidate edges independently checked for static clearance.
  Optional collinear longer lane edges were tested; not primary.
- `causal.py`: complete first-pass coverage, weighted directed terminal
  dependency hints, actual conflict witnesses, exact-ejection subset repair
  and bounded ejection chain; optional late-goal release and suffix retiming.
  Equal-cardinality states permitted subject to tabu. Neither a PBS
  implementation nor proof of independence/novelty.
- `macro.cpp`: priority inheritance-inspired synchronous rest-to-rest
  coordinated macro steps, geometric conflict-aware recursion/backtracking,
  optional safe decongestion prefix. No PIBT completeness claim; finite
  horizon, disc and motion models differ.
- `hybrid.py`: full assignment using relaxed reservation witnesses to
  populate missing robots, conflict-weighted min-conflicts and pair repair.
  Conflicts allowed in search states, never final solutions. No PR.
- `solver.py --terminal-prune`: optional necessary temporal bounds from
  permanent reservations propagated backwards on static roadmap; edge
  contact implies departure before the reservation's stationary arrival.
  Tested on synthetic feasible/blocked cases; overhead exceeds benefit on
  sampled difficult cases, so disabled by default. Pruning certificate
  is relative to fixed reservations, finite roadmap and horizon, not
  physical infeasibility. Early-prune votes are heuristic, not a minimal
  unsatisfiable set.

## Interpretation
Primary V44 variant intentionally excludes experimental causal, macro,
retiming, hybrid and terminal pruning operators: preliminary negative
results did not merit them. None of these operators should be presented
as proven contribution. Path Relinking is retained in V43 only for historical
control; no new positive evidence justifies a title centered on it.
Native baselines not repeated; V43 supplemental ISS validation remains.
No formal 1,200/4,800 run campaigns. All partial counts are failures.
Development runs were exploratory; commands, raw results and a pre-pruning
source snapshot are retained. Earlier development variants were not all
source-hashed; only the final paired pilot is fully frozen and source-hashed.
Native stats[3] changes meaning from V43 fine interval iterations to V44
recursive refinement visits; raw counts are not directly interchangeable.
