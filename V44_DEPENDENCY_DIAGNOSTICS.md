# CR-PR V44 dependency diagnostics — experimental checkpoint, 2026-12-27

Not a V44 release. No GitHub write. GitHub main was V41 commit
359b47eda37b528c10c1c722032a2a1c7b430065 when checked. The supplied V43
checkpoint is the base; the V44 lane and other intermediate work described
in the conversation was not present as code in the supplied ZIP and is not
reimplemented here. No historical data were changed.

## New findings (development only)
- Old V43 historical logs: Narrow N50 has 33 no-path failures, Warehouse N100
  16 no-path + 1 timeout, Narrow N100 8 no-path, Warehouse N50 51 no-path.
  Warehouse N50's 12 accepted subset repairs were all equal-cardinality;
  none increased planned count. This diagnoses plateau behavior in one case.
  Native -1 means no path returned on this finite graph under current fixed
  reservations, not continuous-space infeasibility.
- Two **distinct**, already validated Warehouse N50 i13001 parent solutions
  (subset and LNS); existing priority equals subset, existing PR/random equal
  LNS. 43 changed trimmed routes, 158 directed cross-parent conflicts.
  Forward direction 43/43 changed routes cannot be copied alone, reverse
  42/43 cannot. Largest SCC 42. Sink-SCC-first schedule yields 9 certified
  prefixes in either direction (some singleton moves are no-ops); most routes
  must switch together, so this is a correctness property, not an optimization
  gain. 'bundles.jsonl' is the initial exploratory output using padded arrays
  and duplicate parent runs, whose changed_routes count may be misleading.
  Use bundles_unique.jsonl for reporting.
- With exact fine-chord swept conflicts the union matrix matches the native
  pair oracle exactly on these parents. Largest SCC over entire horizon 42;
  maximum within fixed 2s, 5s, 10s windows respectively 3, 3, 7. This is one
  parent pair: evidence of temporal aggregation, not proof that independently
  swapping windows is safe. Boundary-state continuity and newly introduced
  collisions still need verification after retiming.
- Fixed donor spatial path with free timing: 7/43 initially blocked donor
  routes can be rescheduled while preserving a pair certificate; 36 no-path
  under this restricted graph; none improved incumbent path length or arrival.
  Each query had 0.15s planning budget; cap was twice max parental arrival,
  not the production horizon. This is an offline counterfactual, no ranking.
- Anchor fragments: 43 routes examined; 19 have common interior rest-time
  anchors (including repeated waits on terminal or start in this count).
  9 distinct hybrid candidates not identical to either parent; 2 pair-certified.
  Both lengthened their incumbent by ~0.138/0.141 m with no arrival reduction.
  Strict shared-interior physical anchors (excluding endpoints): 18/43 at
  same time; 28/43 shared spatial rest waypoint ignoring time.
- Tail compression: after all reservations become static (or ghosts expire),
  use exact static segment/disc collision and compress SIPP interval suffix.
  17 targeted tests passed, 1 third-party warning.
  Paired developmental five cases on current host, V43 vs tail:
  Narrow N50 49->47; WH N100 89->89; Narrow N100 63->62; WH N50 49->49;
  Office N100 both success, 2.859->2.179s external, exact offline audit passed.
  The timing and search paths are exploratory: offline bundle analysis ran
  concurrently during parts of the paired series; blocker vote counts and
  iterations can change with tail shortcut. No performance claim from these
  timings. Tail is additive optional prototype, not a recommendation to freeze it.
  Office N100 trajectory artifacts plus all raw run logs retained.
- No formal pilot or large experiment; no high-density success breakthrough.

## Reproduce
Overlay this checkpoint on the unpacked V43 crpr_framework directory.
Use Python with requirements.txt and requirements-fcl.txt installed.
From repository root:
```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v43/kernel.cpp -o scripts/experimental/v43/kernel.so
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v44_tail/kernel.cpp -o scripts/experimental/v44_tail/kernel.so
python -m pytest -q tests/test_v44_tail_diagnostic.py
A=outputs/v43/pilot/fresh_Warehouse_N50_i13001_subset_0.npz
B=outputs/v43/pilot/ablation_Warehouse_N50_i13001_lns_0.npz
python scripts/experimental/v44_tail/bundle_analysis.py "$A" "$B"
python scripts/experimental/v44_tail/bundle_analysis.py "$B" "$A"
python scripts/experimental/v44_tail/spatial_donor.py "$A" "$B"
python scripts/experimental/v44_tail/event_dependency.py "$A" "$B"
python scripts/experimental/v44_tail/anchor_splice.py "$A" "$B"
python scripts/experimental/v44_tail/paired_diagnostic.py
```
The final command creates outputs/v44_tail_reproduction (must not already exist).
Do not run it concurrently with other diagnostics for timing comparisons.
Full V43 regression suite not repeated: only targeted new tests.
