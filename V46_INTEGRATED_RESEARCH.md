# CR-PR V45/V46 integrated research checkpoint — 2026-12-27
**Experimental, not a submission-ready release.** No changes to GitHub main or prior V39 data; no formal large-scale campaign. V44.5 is the supplied full repository snapshot (its internal files call it V44). This archive preserves its source and evidence, the other V44 dependency diagnostics, and all new V45/V46 source and run records.

## Integration decisions
- Keep the V44.5 capacity-aware lanes, SIPP, optimized collision kernel, validated FCL/analytic primitives and original map, radius, dt, endpoint, speed and acceleration. Keep its same physical trajectory horizon and 5 s external wall budget. V44.5 independent paired pilot: 3/6 vs V43 3/6; Office same paths, lower runtime. See `V44_5_CHECKPOINT_REPORT.md`.
- Keep all V44.5 negative optional flows, long edges, terminal-pruning, macro and causal/hybrid variants as diagnostics, not enabled by default. The two V44 branches are not mutually exclusive. The other dependency diagnostic used *distinct* Warehouse N50 parent solutions: 43 of 43 changed routes blocked direct forward replacement; SCC 42 across whole horizon vs max 3 in fixed 5 s windows. See `V44_DEPENDENCY_DIAGNOSTICS.md`, `outputs/v44_tail`, `outputs/v43/pilot` (two historical parent trajectories and matched input). Not evidence that arbitrary time-window swaps are safe. Optional tail shortcut stays disabled: V44.5 already optimized stationary tail and its own tested unchanged-path runtime.
- Do not force Path Relinking as paper contribution. V45 uses a bounded custom LaCAM/PIBT-inspired joint configuration search, NOT upstream LaCAM*, not complete, optimal or novel as such. Goal-reaching agents may move away; synchronized rest-to-rest primitive sweeps conservatively checked. V46 explores local joint repair, compressed schedules, event dependency closure, and a budget-sharing complementary planner. These are engineering and research candidates requiring ablations.
- Relevant literature boundaries: LaCAM (https://arxiv.org/abs/2211.13432), LaCAM* (https://arxiv.org/abs/2305.03632), Goal-Branching LaCAM (https://arxiv.org/abs/2611.07528), SSSP (https://arxiv.org/abs/2203.00315). Discrete-grid results cannot be directly extrapolated to swept disc motions. CCBS, SIPP, PBS, LNS and PSIPP/CTC are prior art; no claim of first ordering/temporal constraint method.

## V45 and V46 development evidence (not generalization results)
- V45 full joint search: compared fixed single-successor and multi-branch on four old instances (8 runs). Both solved Narrow N20. Office N50 single branch succeeded; multi-branch failed. Old WH100 and Narrow50 failed within original horizon. Simultaneous goal count is NOT the V44.5 partial reservation planned count.
- Old WH100 original 82.25 s motion horizon, joint fixed within horizon reached 93 simultaneous goals. Internally doubling horizon produced full 100, makespan 85.46 s, independently audited including exact primitive reconstruction, analytical 1 m/s and 2 m/s², zero collision/endpoint errors, FCL. External repeat 1.354 s including start, online validation and save; independent offline audit 1.170 s. **Diagnostic only, not strict success** due to horizon. Output `outputs/v46/old_relaxed_external`.
- Fixed-wait compression of synchronized steps, then restricted spatial SIPP, fine independent shortening, then causal event bundle shifts all explored. Old WH100 best planned seed 84.09 s compressed to 83.10 s (five late robots, 33 single-event and 10 bundle commits in `trim_bundle_WH100.json`, 421 and 313 attempts respectively; one accepted group had four agents). Pair-screened during repair, not final FCL/audit because it did not fit cap. Thus not a validated full compressed trajectory. Practical gap 0.85 s to original cap. Coarse grouping ended with six late, no success. Per-step slot-adaptive variant reached 85 simultaneously; not a gain.
- Structured development portfolio over four slot sizes x six seeds: full joint seeds under doubled motion horizon 12/24 for old WH100, 3/24 for old N50, 0/24 for old N100. Best planned fine ticks 8409, 6952, no solution respectively; selection is developer exploration, not independent success probability.
- Local joint replan with fixed external trajectories and actual external witness votes: Narrow50 warm-start 48 -> 48 with 55 coordinated attempts; 0 gains. No default enable.
- Transactional joint successor: start from safe all-wait, commit actual dependency-linked moves or roll back, keeping independent progress if a blocked root fails. Synthetic blocked root test. Old Narrow100 initial V45 generated zero successors, transactional generated 22 within original horizon, reached only eight simultaneous goals. Relaxed diagnostic: old Narrow50 complete50, makespan85.47 s, 0.865 s external; old WH100 complete100, makespan85.36 s, 1.153 s external; both independent offline audited, both > original horizon (51.25/82.25 s), NOT strict successes. Narrow100 still failed. Not enabled in primary portfolio.
- Single-agent minimum rest-to-rest graph times max 22.33 s / 22.57 s / 42.26 s for old Narrow50/Narrow100/WH100, cap 51.25/51.25/82.25 s; no isolated robot exceeds cap. Old Narrow100 requires 22 left->right + 22 right->left crossings at each of two narrow wall cuts, 44 each. Counts do not establish a physical throughput lower bound or infeasibility; lateral clearance and order matter. No solver's finite failure proves global infeasibility.
- Engineering errors (import-path test setup, np.int64 JSON serialization, fine loop bool negation and adaptive variable shadow) were corrected, and available earlier logs retained separately. They are not scientific no-path results. V45 early wrapper/runner source hashes predate diagnostic options; original C++ unchanged. All recorded V46 protocol-listed source checks matched at checkpoint. Historical development runs are not all fully frozen.

## First fresh paired exploration (ID15001, one seed)
Same hashes and external wall 5 s, sequential alternating order. Each strict success passed online validation and separate offline audit. Fine is the independent V46 experimental solver, not the later budget-sharing portfolio. 10 runs / 5 paired cases.

| Case | V44.5 | V46 fine | Notes |
|---|---:|---:|---|
| Narrow N50 | 3.749 s success | fail 4.193 s | later fallback needed |
| Narrow N100 | fail 4.020 s | fail 0.591 s | partial / no complete seed |
| Office N100 | 1.693 s success | 1.142 s success | makespan79.97 ->74.40 s |
| Warehouse N50 | 0.785 s success | 0.579 s success | makespan52.47 ->61.05 s; route length 1006.36 ->1356.46 m |
| Warehouse N100 | fail 4.017 s (93/100 planned) | **1.092 s strict success** | actual makespan73.31 s vs cap82.25 s |

Both 3/5; success complementarity, not success-rate increase. Source/input hashes and raw trajectories in `outputs/v46/fresh_pair`. No use of ID15001 in the next validation set.

## V46 shared-budget portfolio: recommended next experimental candidate
`portfolio_solver.py`: fixed 4 seeds (seed + j), first cheap joint search stage limited to 0.38 s in process; no map-dependent adaptive seed tuning. Compress the synchronized primitive schedule to original dt; only candidates inside ORIGINAL horizon are eligible for validation. If no such fully validated solution, call V44.5 reservation+subset on the same instance with the **same absolute deadline**, not a reset. Both branches require the same strict online validation and separate offline audit. V46 fine event repair and transactional successor are retained but disabled in the portfolio. Portfolio's contribution is practical complementarity, not a claim of state-of-the-art novelty.

Second fresh paired exploration (ID16001, 6 cases, seed0 only), fixed after development, 12 runs (alternate order), identical input hashes, external 5 s incl startup/import/online verification/save/exit. Offline audit cannot rescue a timeout.

| Case | V44.5 | V46 shared budget | Chosen stage |
|---|---:|---:|---|
| Narrow N50 | 1.786 s success | 1.689 s success | reservation fallback |
| Narrow N100 | fail 4.021 s,69/100 | fail 4.008 s,69/100 | reservation fallback |
| Office N50 | 0.895 s success | 0.725 s success | joint compressed |
| Office N100 | 1.997 s success | 1.162 s success | joint compressed |
| Warehouse N50 | 0.818 s success | 0.628 s success | joint compressed |
| Warehouse N100 | fail 4.019 s,96/100 | **1.289 s strict success** | joint compressed |

V44.5 4/6 vs portfolio 5/6; one discordant success, not statistical superiority. The two distinct WH100 successes across ID15001 and ID16001 are genuine within original horizon and verified. The latest WH100 makespan 75.20 s and route length 2634.68 m. On shared successes, joint solutions can be longer (e.g. WH50 length897.15 ->1157.25 m, makespan51.97 ->56.59 s; Office50 makespan61.97 ->63.43 s); first feasible solution selection is not a path-quality optimizer. No claim of uniform quality improvement. Exact hashes, commands, source lists, stdout/stderr, complete trajectories, audit and unsuccessful runs in `outputs/v46/portfolio_fresh_pair`.

## Reproduce, from repository root on Linux
Use Python 3.12 or compatible, g++ C++17, requirements including python-fcl 0.7.0.8. Native baselines are the V41 integration scripts with earlier evidence archived; not recompiled/rebenchmarked this round. Do not use historical V39 tables for new evaluation.
```bash
python -m pip install -r requirements-fcl.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
for variant in v42 v43 v44 v44_flow v44_tail; do
  g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/$variant/kernel.cpp -o scripts/experimental/$variant/kernel.so
done
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v44/macro.cpp -o scripts/experimental/v44/libmacro.so
g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v45/joint.cpp -o scripts/experimental/v45/joint.so
for variant in local_joint adaptive transaction; do
  g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v46/$variant.cpp -o scripts/experimental/v46/$variant.so
done
python -m pytest -q
python scripts/experimental/v46/run_portfolio.py --out outputs/v46/reproduction_portfolio --modes fast_lanes,portfolio outputs/v46/portfolio_frozen_inputs/*.npz
python scripts/experimental/v45/run_development.py --out outputs/v46/reproduction_fine --modes fast_lanes,fine outputs/v46/frozen_inputs/*.npz
python scripts/experimental/v46/run_transaction.py --out outputs/v46/reproduction_transaction --modes transaction_fixed,transaction_relaxed outputs/v42_next/inputs/Narrow_N50_i11000.npz outputs/v42_next/inputs/Narrow_N100_i11000.npz outputs/v42_next/inputs/Warehouse_N100_i11000.npz
python scripts/experimental/v46/horizon_lower_bound.py
```
Native shared libraries intentionally excluded from archive, compile locally. Reproduction timing varies by host. Avoid concurrent CPU-heavy jobs. Absolute paths in recorded protocol/commands refer to original host; commands above use relative equivalent. Use new output directories; existing raw results retained.

## Next research gates
1. **Narrow N100:** do not expand its 93-agent static SCC indiscriminately. Detect per-wall entrance/exit events and space for terminal release / refuge; derive dynamic direction changes and safe admission constraints, with a fallback when restrictive traffic rules fail. Use actual conflict-event graph, not static robot total priority. Use synthetic narrow crossing/refuge/terminal-cycle tests; time-indexed SCCs alone do not ensure compatible boundary states. Compare same graph and same time budget against V46 portfolio, equal-budget plain subset and random matched, isolating event scheduler contribution.
2. Separate proof of physical feasible path, finite roadmap/horizon feasibility, and computational success. Old WH100 is physically solved but exceeds current horizon. A physically meaningful deadline is not specified by the original problem; a future *predeclared*, identical horizon for every method and makespan reports may be scientifically justified, but retain strict old-horizon accounting. Never relabel relaxed runs as successes.
3. Optimize quality only from a certified feasible joint seed. Asynchronous schedule / variable event ordering with forbidden relative offsets and motion primitive contracts may replace PR, but no exact interval scheduler has yet been implemented. Establish separate success and quality results (path length, makespan, arrival sum, time-to-first-solution), including failures.
4. Run predeclared independent repeated-instance pilot across all three maps and N20/50/80/100 with matched SOTA domain and consistent budget. Freeze full protocol before formal runs; never assert algorithm advantage from just two WH100 examples. Treat increased route length as a known tradeoff. New evolutionary/tabu/PR search not required unless independent gain evidenced; if SWEVO scope depends on evolutionary contribution, demonstrate an actual search operator advantage or reconsider venue.

## Checkpoint validation
Full suite after installing already-declared missing `tabulate` dependency: **148 passed, 13 warnings**. First attempt 147 passed / one missing dependency failure retained as `outputs/v46/pytest_full_missing_tabulate.txt`. No test altered to bypass the missing dependency. New V45/V46 tests include refuge swap, existing external dynamic conflict, future goal hold, uniform duration compression, causal bundle shifting, adaptive step safety, and a blocked-root transaction with unrelated progress. Existing V44 tail diagnostic tests are included. Test success is regression evidence, not proof of completeness or of high-density performance.
