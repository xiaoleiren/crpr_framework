# CR-PR V47 experimental checkpoint — 2026-12-27

**Status:** development research, not a formal result or submission-ready release. No GitHub main update. No large formal campaign. V46 remains preserved in the previous Library checkpoint; this archive carries full repository source, build instructions, V47 evidence and the old frozen inputs needed by V47. It intentionally does not duplicate all historical outputs. Overlay on the V46 checkpoint to access earlier results.

## What changed

- `events.cpp`: bounded asynchronous joint event search with individual rest-to-rest duration, fine swept checks, relative time-offset cache, recursive multi-blocker movement transaction/rollback, persistent goal hold. No completeness claim.
- `event_solver.py`: same physical environment/radius/speed/acceleration and horizon as V46. Gate geometry identifies a conservative one-lane cut heuristic. The default portfolio chooses the async branch only when no such narrow cut is detected, following exploratory evidence; this is a heuristic, not a feasibility theorem.
- `portfolio_solver.py`: V46 compressed joint stage (0.38s), async stage (up to 0.68s, when applicable), V44.5 reservation/subset fallback; one external deadline. First fully validated incumbent retained. Additional conventional fixed-reservation SIPP single-agent replanning with up to 40 candidate plans and 0.85s internal quality budget when validation reserve permits. Accept only nonincreasing length and arrival; full joint validation before committing. CLI toggles no-quality and no-async. Runtime increases; preserve online validation/save and external 5s cutoff.
- `window_quality.py`: local rest-anchored shortcuts and two-agent causal edit, not enabled in default. Equal-candidate-count development comparison against greedy/random; causal version did not consistently beat random.
- `gate_events.cpp`: separate experimental hard dynamic directional admission/phase switch. Not integrated by default: failed old Narrow N50/N100.
- `audit_horizon.py` and `audit_batch.py`: explicit independent original time-horizon check. Timed successful runs had prior V43 independent analytic reconstruction + FCL + continuous geometric certificate. Standalone quality experiments separately audited. All 44 archived timed-success or quality-diagnostic outputs passed independent/certificate and horizon checks. They are runs/trajectories, not 44 independent instances.

## Exact observed paired results — fresh ID17001/17002, single seed

V46 = portfolio, V47 = v47; all wall-time values include process startup, graph construction, search, online strict checks, result save and process exit. Independent offline audit is additional and cannot rescue a timed failure. Same frozen instance/hash for corresponding pair. One or two independent instances per tested cell; no inference from tiny samples.

| Case | V46 success/time s | V47 success/time s | V46 -> V47 distance m | V46 -> V47 makespan s |
|---|---:|---:|---:|---:|
| Narrow N50 i17001 | yes /1.583 | yes /2.109 | 590.13 → 561.46 | 50.97 → 50.97 |
| Narrow N100 i17001 | no /4.014 | no /4.013 | — | — |
| Office N50 i17001 | yes /0.785 | yes /1.399 | 1515.45 → 1420.17 | 74.32 → 74.32 |
| Office N100 i17001 | yes /1.137 | yes /2.471 | 2816.03 → 2694.55 | 72.06 → 72.06 |
| Warehouse N50 i17001 | yes /0.642 | yes /1.432 | 1236.19 → 983.24 | 65.04 → 57.79 |
| Warehouse N100 i17001 | yes /1.315 | yes /2.646 | 2847.66 → 2428.39 | 69.89 → 67.97 |
| Narrow N100 i17002 | no /4.016 | no /4.013 | — | — |
| Office N100 i17002 | yes /1.243 | yes /2.359 | 2799.64 → 2684.16 | 69.53 → 69.47 |
| Warehouse N100 i17002 | no /4.027 | yes /3.060 | — → 2588.90 | — → 81.22 |

Totals 6/9 vs 7/9: one positive discordant pair, not evidence of population-level superiority or statistical significance. Six jointly successful cases all reduce path length, three improve makespan, but elapsed time increases on every shared success. On first cohort V47 no-quality has same metrics as V46 for all five common successes. V47 still fails both fresh Narrow N100 cases (63 and 70 planned; not joint completion). No fresh N20/N80 comparison herein.

## Development old WH100 and experimental alternatives

Old WH100 i11000 was formerly difficult: V46 88/100 (4.073s), V47 no-async 88/100 (4.012s), V47 no-quality complete (1.412s, 3022.84m, 73.97s physical makespan), full V47 complete (3.009s, 2664.53m, 72.72s). The separately timed standalone async implementation solved it in 1.164s with same length and makespan; earlier longer-horizon V46 diagnostic cannot count as a strict success. Fresh WH100 i17002: async alone complete 1.221s, 3029.18m, 82.22s; V46 fails 95/100; V47 completes within 5s. This is evidence of usefulness in these instances, not overall dominance. Asynchronous mode alone does not solve old Narrow50/N100 or fresh Narrow100; soft direction or hard phase changes do not establish a benefit. A count of simultaneous goals in joint event search is not equivalent to count of individually reservation-planned agents.

Standalone quality control (`quality_dev` 9 runs; `replan_dev` 6 runs) uses pre-existing solutions, not full timed solver comparisons. On old WH100, excess-ranked replanning: 3022.84→2595.54m, 73.97→72.72s, random-matched 2782.13m/73.47s. Full timed portfolio produces 2664.53m instead, since same overall deadline. Random rereservation outperforms excess-ranked on Narrow20 by distance. Causal shortcut did not consistently outperform random; not default. This is conventional quality repair, not a novel evolutionary mechanism.

## Raw evidence and integrity

44 recorded successful/quality output trajectories audited (29 strict timed successful records +15 standalone quality diagnostics). Fresh two cohorts 27 total timed runs including V46, V47, no-quality or standalone event; old integrated 4; old event pair 10; gate 3. All failures retained. Source hashes in each frozen protocol matched files in the restored working tree. Original V46 tests run with V47 regression additions; see exact test logs. Early environment lacked FCL and pytest; exact FCL 0.7.0.8 / declared tabulate restored, pytest installed, initial incomplete diagnostic files kept under dev_pre_dependency, excluded from results. Early stderr not fully captured. Environment metadata in outputs/v47/environment.json. All raw binaries are original trajectory data. The previously integrated native baselines were not recompiled or formally evaluated this round.

## Reproduce

Use V46_INTEGRATED_RESEARCH.md build commands first, from repository root. Overlay this archive on V46 for prior raw experiments. Additional commands:
```bash
python -m pip install -r requirements-fcl.txt
python -m pip install pytest
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
for f in events gate_events; do
  g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v47/$f.cpp -o scripts/experimental/v47/$f.so
done
python -m pytest -q
python scripts/experimental/v47/run_portfolio.py --out outputs/v47/repro_pair --modes portfolio,v47,v47_noquality outputs/v47/frozen_inputs/*.npz
python scripts/experimental/v47/run_portfolio.py --out outputs/v47/repro_high --modes portfolio,event,v47 outputs/v47/frozen_inputs_high/*.npz
python scripts/experimental/v47/run_portfolio.py --out outputs/v47/repro_old --modes portfolio,v47,v47_noquality,v47_noasync outputs/v42_next/inputs/Warehouse_N100_i11000.npz
python scripts/experimental/v47/audit_horizon.py outputs/v47/frozen_inputs_high/Warehouse_N100_i17002.npz outputs/v47/fresh_high/Warehouse_N100_i17002_v47_s0.npz
```
Recorded absolute paths refer to the previous execution root. Reproduce with relative paths, new output dirs, no simultaneous heavy CPU load, same parameters. Wall time varies by host. Shared libraries must be rebuilt from source.

## Submission decision

Follow SUBMISSION_GATE_V47.md. Do not frame asynchronous PIBT or SIPP as novel in isolation (LSRP https://arxiv.org/abs/2412.11678 already combines asynchronous rule scheduling and PIBT on graphs). A new resource-event coordination/search innovation must earn independent contribution via matched controls; otherwise reconsider SWEVO venue fit. The next target is narrow corridor transit resource admission and endpoint release with dynamically adjusted, local event precedence rather than fixed global robot priority. Need representative independent N80/N100 and all maps; quality, baseline fairness, honest statistical decision and current manuscript alignment remain mandatory. No formal campaign before method gate.

**Regression:** 153 passed, 13 warnings (see outputs/v47/pytest_full.txt).
