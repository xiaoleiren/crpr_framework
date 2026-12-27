# V52: opt-in research diagnostics, not a replacement for V51

The goal is a discriminator between gate transit capacity, individual
realizability and multi-agent approach/exit coordination. A gate schedule
is a relaxation conditioned on chosen primitives and static travel lower
bounds, not a proof of full feasibility or infeasibility. A two-phase sweep
is only an experimental restriction. Independent full trajectory geometry,
kinematics, goal holding, original horizon and external deadline remain
the success criteria. No default/main changes.

## Components

* `gate_schedule.py`: directed active-transit collision lookup, greedy
  alternative batch orders using static approach and suffix lower bounds,
  optional time windows and conditional terminal admission evidence.
* `slot_solver.py`: scheduled, order-only, terminal, cached and same-roadmap
  control variants. Slot restrictions can be relaxed on failed requests;
  they are not final certificates. The variants are research only.
* `oracle_ladder.py`: offline per-request exact-slot/flexible realization
  and sequential full reservation diagnostics. Not a timed 5-second solver.
* `conflict_atlas.py`: fine-grid inflated relative-chord classification
  of conflicts among individually realized, mutually incompatible paths.
  Categories are event membership, not proof of a causal obstruction.
  Time-window components are undirected, not the V44 directional SCC.
* `cached_kernel.cpp` and `cached_wait.py`: experimental per-owner immutable
  full-route stationary-node masks and bitset aggregation. Moving edge
  checks are unchanged. The cache was not promoted to default; it is not
  a demonstrated speedup. No partial-active reservations are supported.

## Build and run

Build prior native extensions as described in their README files, then:

```bash
bash scripts/experimental/v52/build.sh
PYTHONPATH=. python -m pytest -q scripts/experimental/v52/test_v52.py
PYTHONPATH=. python scripts/experimental/v52/run_pair.py --out /tmp/v52_pair \
  --modes v52order,v52control,v51release /path/to/Narrow_instance.npz
PYTHONPATH=. python scripts/experimental/v52/oracle_ladder.py \
  --out /tmp/v52_ladder.jsonl /path/to/Narrow_instance.npz
PYTHONPATH=. python scripts/experimental/v52/conflict_atlas.py \
  --out /tmp/v52_atlas.jsonl /path/to/Narrow_instance.npz
```

Run sequentially, one thread for BLAS, with the same physical constraints
and external deadline for each arm. Offline diagnostics cannot rescue a
failed timed run. Public branch contains source only; raw research inputs,
results, trajectories and detailed report are retained privately.
