# V54 — restricted geometry diagnostics and room admission research
Research only; not a replacement for main/V51. The frozen V53 base is
`ef5c3fe6837b26d985a56a08d8437e74589e6e9b`. Changes to V53 are optional
hooks; defaults are unchanged. No physical-model, objective, safety or
horizon change is made to strict tests.

## Modules
- `capacity_schedule.py`: half-open active room fragment occupancy
  (transits excluded). Endpoint maxima are **reference loads**, not proven
  physical capacities. Candidate ranking minimizes max relative excess,
  then squared excess, then absolute peak; CP-SAT models temporal
  order/track and optional direction interleavings, not full MAPF.
- `capacity_solver.py`: V53 hard fragment search with selector only (peak),
  optional batch/CP, ownership repair, or bounded joint repair.
- `joint_repair.py` / `constrained_kernel.cpp`: exact action-departure CBS
  for a small fragment group, fixed external reservations. Node and time
  caps return UNKNOWN. No general continuous-space infeasibility claim.
- `feedback.py`: only rechecked exhausted conditional fragment searches
  produce temporal no-goods containing the adjacent handoffs and retained
  blocking transits. Core reduction is bounded, not claimed minimal.
- `rolling_solver.py` / `rolling_kernel.cpp`: all-agent asynchronous
  joint configuration beam with in-flight primitives, exact/flexible
  fixed-order or ready-first batch gate admission. Bounded retries,
  rollback; no completeness claim. Rolling failure is not proof.
- `geometry_retime.py`: lazy CP-SAT over movement start times on fixed
  complete geometry, all rest waits and final holds included. Exact
  forbidden relative moving lags and stationary interval disjunctions.
  Lazy model infeasibility implies infeasibility for this fixed geometry
  and specified timing/constraint model only; unknown is not infeasible.
- `retime_oracle.py`: independent NumPy fine relative-chord joint tick BFS
  for small fixed-route problems; no simultaneous idle wait required.
- `retime_diagnostics.py`: use exact saved geometry; original-H and 2H
  free-order controls (offline only), real audited positive control,
  independent fixed-geometry pair BFS.
- `pair_retime_kernel.cpp` / `geometry_select.py`: exact pair timing DP
  for fixed movement sequences; scan all pairs, optimal minimum vertex
  cover, finite candidate selection with no-gooods for proven pair
  incompatibilities, then full retime. Optional sufficient owner-assumption
  core expansion uses existing generator; never cuts from UNKNOWN.
- `core_repair_probe.py`: regenerate only one owner in each fixed-geometry
  pair core while the other timed path is reserved. Other robots omitted;
  this is diagnostic pair validity, never instance-level success.
- `window_atlas.py`: exact fine-grid conflict-time window graph analysis;
  disconnectedness is descriptive, not a legal seam construction.
- `run.py`: serial 5s or explicitly wide diagnostics, external deadline,
  original online validator and separate independent audit for timed success.

## Build / reproduce (repository root)
```bash
python -m pip install -r requirements-experimental.txt
for f in $(find scripts/experimental -name '*.cpp'); do
  o=${f%.cpp}.so
  case $f in
    */v44/macro.cpp) o=${f%/*}/libmacro.so;;
    */v49/joint_shortcut.cpp) o=${f%/*}/joint_shortcut_kernel.so;;
  esac
  g++ -std=c++17 -O3 -fPIC -shared "$f" -o "$o"
done
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests scripts/experimental/v49/test_schedule.py scripts/experimental/v50/test_v50.py scripts/experimental/v51/test_v51.py scripts/experimental/v52/test_v52.py scripts/experimental/v53/test_v53.py scripts/experimental/v54/test_v54.py
python scripts/experimental/v54/run.py --out NEW --modes v53,peak,peakjoint,v51release_staggered INPUT.npz
python scripts/experimental/v54/run.py --out NEW_WIDE --budget 25 --modes v53,peak,peakjoint,roll0,roll1,roll2,v51release_staggered N60.npz
python scripts/experimental/v54/geometry_retime.py N60.npz --out NEW_GEOMETRY --budget 12 --deltas 1,2,4,8,all
python scripts/experimental/v54/geometry_select.py N60.npz --geom NEW_GEOMETRY/Narrow_N60_i23960_geometry.npz --out NEW_SELECT.json --budget 60 --expand-cores
```
Preliminary scripts used filename `v54/schedule_solver.py`; renamed to
`capacity_solver.py` to avoid a legacy V49 import-name collision. The
earlier runner records retain the original path and hashes. Use the new
runner for replay. Historical private cases and raw evidence are in the
private checkpoint, not the public repository.
