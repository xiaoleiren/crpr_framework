# V53: active room-fragment planning and interface-aware gate assignment

Research only; no replacement for the default planner. V53 decomposes a
route into exact rest-to-rest gate transits and room-induced motion
fragments with absolute begin/end ticks. Reservations occupy their
**closed active intervals only**. The final assembly covers the full
original horizon (final goal holding retained); independently verified
whole paths, not individually feasible fragments, determine success.

## Modules
- `fragment_kernel.cpp`, `fragments.py`: arbitrary endpoints, exact
  handoff time, temporary occupancy, conservative swept intervals, and
  reverse time. The mask is symmetric and the graph is finite.
- `region_schedule.py`: fixed two-track gate-slot candidates, room-only
  distance lower bounds, minimum launch gap, and switch clearance.
- `reassign.py`: exchange ownership of two slots for the same gate and
  direction, preserving the set of active geometry/time primitives;
  revalidate all affected room fragments; accept only proved reduction
  of conditional failures. UNKNOWN is not a proof of infeasibility.
- `interface_probe.py`, `assignment_probe.py`, `frozen_probe.py`:
  offline conditional feasibility diagnostics. They do NOT solve
  simultaneous room trajectories.
- `fragment_solver.py`: hard fragment commitment and ejection repair,
  optionally precomputing ownership corrections (`matched`).
- `soft_fragment_solver.py`: conflict descent with all provisional
  pieces; a conflicted state is never a valid complete solution.
- `admission_solver.py`: flexible chain admission, only reserving a
  slot after a complete compatible chain is constructed, with optional
  full-route fallback.

## Reproduction
Build prior native dependencies according to V51/V52, then:
```bash
bash scripts/experimental/v53/build.sh
PYTHONPATH=. python -m pytest -q scripts/experimental/v53/test_v53.py
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/experimental/v53/frozen_probe.py --out /tmp/interfaces.jsonl /path/to/Narrow_instance.npz
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/experimental/v53/run_pair.py --out /tmp/v53pair --modes v53matched,v53fragment,v51release /path/to/Narrow_instance.npz
```

The two-gate direction sweep and room-only paths deliberately restrict
search; neither conditional failures nor global search failures prove
continuous-space infeasibility. The 0.50/0.75-second minimum launch-gap
comparison is for this graph and selected timetable family, not a
universal optimum. Fixed transits are not a proof of whole-traffic
feasibility. Raw private inputs/results are not committed to the public
repository.
