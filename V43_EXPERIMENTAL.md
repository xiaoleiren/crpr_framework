# CR-PR V43 experimental recovery (NOT a formal release)
Base: V41 public main commit 359b47eda37b528c10c1c722032a2a1c7b430065;
reference tree 1b642b1a9f4097445fcda70ae5fe35c4981860b0.
Apply V42 then V43 incremental patch, or the combined patch. No main update.
Original V39 implementation/data are historical, not reproducible from this code.

## Run
From the repo root after applying both patches:
```bash
python -m pip install -r requirements.txt -r requirements-fcl.txt
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v43/kernel.cpp -o scripts/experimental/v43/kernel.so
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/experimental/v43/benchmark_small.py --out outputs/v43/reproduction
```
The pilot also expects frozen V42 input files under outputs/v42_next/inputs;
copy from the checkpoint. The output directory must not already exist.
For single cases:
```bash
PYTHONPATH=. python scripts/experimental/v43/solver.py <instance.npz> --sipp --coalition --order cut --cut-repair --output trajectory.npz
PYTHONPATH=. python scripts/experimental/v43/relink.py <instance.npz> --mode relink --output trajectory.npz
PYTHONPATH=. python scripts/experimental/v43/audit.py <instance.npz> trajectory.npz
```
Single-case internal wall times are NOT the external 5-second result.
Native library is generated from source and not part of the patch.

## Algorithm and experiment boundaries
- Physical map, radius, acceleration, velocity, endpoints and fine sampling unchanged.
  Roadmap spacing 0.75 m, scheduling bins 0.25 s, rest-to-rest trapezoid at each edge;
  finite shared horizon is still the V42 relaxed policy, NOT an individual V39 deadline.
- SIPP safe intervals are based on synchronized swept checks; earliest rest arrival
  dominates later arrivals only within an interval, and terminal occupancy is permanent.
  This is a weighted finite-roadmap heuristic, not a complete continuous planner.
- Terminal-cut scores diagnose which individual parked robot disconnects a demand on
  this graph. No proof of infeasibility in continuous space. Conflict-guided coalition
  repair reorders subsets, does not call a global optimizer. Optional temporary start
  guards, reverse planning, extra edges, and delayed arrival were exploratory.
- Separate complete-assignment experiment: exact pair-conflict search objective with
  conservative analytic interpolation margin; score is lexicographic count of
  conflicting pairs, maximum arrival ticks, sum of arrival ticks (not path-length SoC).
  Archive capacity 6 preserves best and diversity (Hamming on primitive sequence/ticks).
  Directed route substitutions from one fixed guide decrease Hamming distance by one.
  Random-matched uses archive donor substitutions, same width, steps, pair evaluator
  and selection rule; realized evaluation counts can differ under the wall-clock limit.
  LNS uses the same complete-assignment initialization and repair but no crossover.
  Pure priority/subset variants have a different initialization and are useful
  practical controls, not isolated path-relinking ablation. No claim of independent
  benefit without paired pilot replication.
- At fine step dt, an analytic primitive has acceleration norm <= a_max, so the
  interpolation error to its endpoint chord is <= a_max*dt^2/8. Pair clearance
  therefore uses diameter + a_max*dt^2/4 (0.00005 m here), plus a 1 nm guard
  in search. Static center remains on its verified straight segment.
  The online gate requires FCL, independent sampled geometry and finite differences,
  endpoints, and the fine-chord pair certificate. Offline independent reconstruction
  checks actual primitive durations, endpoints, static geometry, and sample matching,
  then repeats all gate checks; its time is recorded separately. No offline success
  may rescue a wall-time failure. Certifier's reported minimum is over tested pairs,
  not an exact globally minimized clearance.
- External protocol counts launch/import, graph, initialization, search, online
  validation, serialization and exit. 4.88s soft deadline leaves output slack;
  actual observed wall <=5s is required. A fresh independent instance means a new
  instance hash, not a different algorithm seed. Protocol uses one seed per case;
  no population inference, no 1,200 or 4,800 run campaigns.
- Raw native counters are expanded states, free-edge tests, reservation block
  visits, fine swept tests. They are operation counts, not mutually exclusive
  elapsed phases. Worker times distinguish graph/init, search, independent/FCL/
  certificate; external minus worker elapsed is overhead including imports/output.
- Neither the original V39 FCL project nor the five external SOTA algorithms are
  revalidated by the V43 pilot. V41 adapters remain unmodified; fair SOTA comparison
  and ISS-MAPF-LNS learning solver validation are outstanding experimental gates.
