# V55 — compatible timed-route witnesses and transactional compression

Research only. V51 (`release`, same `staggered` graph) remains the performance
baseline. V54 is not replaced. The physical map, start/goal ownership, disc
radius, analytic rest-to-rest primitives, fine sample interval, and final
strict horizon are unchanged. A relaxed-horizon *construction witness* is
not a solution to the original bounded-horizon instance.

## Method

1. `witness_compress.py`: maintain the full spatial configuration. Execute
   serial collision-free graph routes against every other stationary disc.
   In a stalled configuration, find a low-obstruction desired route and
   relocate its actual spatial blockers to reachable parking positions that
   clear its swept tube. Temporary departure from a goal is allowed exactly
   as in the existing final-arrival metric, but every owner must end at its
   own goal. Search is heuristic, not complete. Pack serial move blocks
   earlier only when all existing trajectories, including stationary tails,
   are compatible. The unchanged serial execution is a safe fallback.
2. `lns.py`: retain a complete, collision-free timed incumbent. A subset of
   owners is temporarily released during planning; all are mandatory at
   transaction commit. Use the existing native SIPP to generate alternate
   timed geometries with fixed exterior reservations. Check all new paths
   pairwise against one another and every exterior path. Rank outcomes
   lexicographically by max primitive end tick and sum of end ticks; occasional
   bounded plateau moves are permitted, and the best witness is preserved.
   `random`, `guided` (nominal timed-path conflict neighbors), and `single`
   (same search with neighborhood size one) use the same warm-up and checks.
   A compatible timed set has one shared assignment, not merely separate
   pair-compatible assignments. Group replan uses sequential generation with
   varied priorities, not an exact joint CP-SAT or a completeness claim.
3. `run.py`: cold end-to-end worker with external deadline; V51 remains
   the baseline. Original horizon and unmodified independent audit required
   for strict success. Warm-start ablations are offline only.
4. `analyze_witness.py` and `goal_dependency.py`: compare spatial sequences,
   waits, travel time, extra crossings, direction batches and goal-contact
   dependencies in actual saved witnesses. Descriptive, not necessary
   claims for arbitrary other routes.

## Build and reproduce

From repository root with dependencies and native libraries as in V54:

```bash
python -m pip install -r requirements-experimental.txt
# See V54 README for compiling all native libraries.
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q scripts/experimental/v55/test_v55.py
# Wide diagnostic: original graph and physical parameters, no original-H
# success credited until compression and independent audit pass.
python scripts/experimental/v55/witness_compress.py INPUT.npz --out WITNESS --seed 2 --budget 100
python scripts/experimental/v55/lns.py INPUT.npz --witness WITNESS/seed.npz --out GUIDED --seed 0 --mode guided --budget 150 --stop-at-horizon
python scripts/experimental/v55/lns.py INPUT.npz --witness WITNESS/seed.npz --out RANDOM --seed 0 --mode random --budget 150 --stop-at-horizon
python scripts/experimental/v55/lns.py INPUT.npz --witness WITNESS/seed.npz --out SINGLE --seed 0 --mode single --budget 150 --stop-at-horizon
python scripts/experimental/v47/audit_horizon.py INPUT.npz RANDOM/strict.npz
python scripts/experimental/v55/run.py --out COLD5 --budget 5 --modes random,v51 INPUT.npz
python scripts/experimental/v55/run.py --out COLD150 --budget 150 --modes random,v51 INPUT.npz
python scripts/experimental/v55/analyze_witness.py INPUT.npz WITNESS/seed.npz RANDOM/strict.npz --out ANALYSIS.json
python scripts/experimental/v55/goal_dependency.py INPUT.npz RANDOM/strict.npz --out GOAL_CONTACTS.json
```

A long complete trajectory is not counted as bounded-horizon success.
Never compare preloaded-witness wall time to a cold baseline as end-to-end
performance. Time-limited stochastic searches can differ across executions.
No private instances or trajectories belong in this branch.

Observed pilot results, negative evidence, and scope: [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md).
