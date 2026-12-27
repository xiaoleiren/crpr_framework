# V51 opt-in research prototype

This directory adds counterfactual reservation-release repair, heuristic
soft reservation proposals, owner-core diagnostics, and staggered portal
transit diagnostics. It does not replace the default planner or alter
the V50 source. No global completeness or minimum-ejection guarantee.
The original physical constraints and strict external success criterion
are preserved. This is a research checkpoint, not a formal release;
high-density Narrow remains unsolved in the current pilot.

Build the historical kernels and this additional kernel from the repo root:
```bash
python -m pip install -r requirements-experimental.txt
bash scripts/experimental/build_kernels.sh
bash scripts/experimental/v51/build.sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
python -m pytest -q tests scripts/experimental/v49/test_schedule.py scripts/experimental/v50/test_v50.py scripts/experimental/v51/test_v51.py
python scripts/experimental/v51/run_pair.py --out outputs/v51/local_pair --modes v50_budget,v51vote,v51release INSTANCE.npz
```

Replace INSTANCE.npz with an authorized instance file. The external driver
counts a success only if the complete trajectory returns within the wall
deadline and the independent audit passes. The core probe and transit
fixture have separate diagnostic budgets; they are not benchmark successes.
Private experimental inputs and raw outputs are not included in this
code-only branch. The local fixtures can be generated from an authorized
Narrow instance via batch_fixture.py.
