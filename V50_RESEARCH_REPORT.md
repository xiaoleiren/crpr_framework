# CR-PR V50 research checkpoint — 2026-12-27

## Scope and baseline

V49 research sources were integrated and verified on GitHub `main` at `e0bb214f303a29e77c12b79b15c6ed2bb893e75d`; V41 entry points and historical data were retained. V50 is an experimental branch, not a production/default replacement. All standard runs use identical frozen physical constraints (r=0.3 m, v=1 m/s, a=2 m/s², dt=0.01 s), original 51.25 s Narrow motion horizon, 5 s external wall deadline, one algorithm seed and independent post-run audit. Failed and partial solutions remain failures. The integration-host full regression took longer than the historical archived run, and time-bounded algorithm outcomes can vary; comparisons use only same-batch external measurements rather than mixing past runtimes.

## Research hypotheses and implementations

1. **Adaptive temporal direction.** Weight continuous separator certificates, finite-roadmap cuts and shortest-reference-route terminal contacts for currently missing demands. Prefer early departure for start blockers, latest arrival for goal blockers; retry in the other direction after failure. This broad policy regressed on the two known N50 successes and did not produce a new strict solution. Static burden does not identify the best actual timing representative, and reverse-heavy diversification can introduce late-start blocking. Its mechanism is not proven; preserve the negative results.
2. **Reverse reservation memoization.** Cache V49's exact reversed reservation construction, keyed by retained immutable Route identity and bounded to 256 entries. Does not change motion search or physical policy. Toy oracle equality: identical path IDs, ticks and samples. Development cache pair preserved 2/2 N50 completions but runtime varied and high-density remained unsolved. Cache hits do not imply end-to-end acceleration.
3. **Certificate-only override in repair.** Retain V49's periodic schedule for new robots; override direction for a previously planned owner only when actual continuous separator evidence points uniquely toward a start/goal blockage among currently outstanding demands. It did not show independent benefit in the four-case development comparison.
4. **Budget-aware coverage.** First-pass coverage under an absolute deadline: spend at most the per-unattempted-demand share of 85% of the search phase, rather than entering repeated repair or pool combination when many agents have never been attempted. Keep periodic repair and reversal cache. On development N80/N100 this reached 80/80 and 100/100 first attempts; 56/80 and 55/100 were initially planned, 56/80 and 58/100 finally planned. Neither is a full solution. The N50 i18001 complete strict solution in 3.198 s is a repeat of a previously solvable development instance, not an unprecedented instance. It beat V47 and the cached periodic control in that same pair. The fresh pilot tests this variant without further tuning.
5. **Wait-only quality improvement with transactional certificates.** Remove only explicit stationary waits, advance unchanged motion primitives and validate all pair interactions including indefinite goal occupancy. Single-agent and paired commits preserve spatial path and speed/acceleration. Ten separately budgeted quality diagnostics on five previously valid V49 parents are not end-to-end feasibility tests. All reduced cumulative terminal-arrival time; none reduced makespan.
6. **Event-closure wait compression.** At target H−1 tick, exclude original options for owners exceeding the target; other owners may keep original or shift their waits. Use the exact finite compatibility model, requiring all owners, not partial coverage. The rich variant adds greater shifts, delayed and redistributed waits only for missing owners and blockers in the compatible partial assignment. If a full assignment is not found, preserve the incumbent. Both basic and rich forms shortened i19011 from 51.25 to 51.00 s (0.25 s); 4/5 parents unchanged. Finite pool OPTIMAL 48/50 or 49/50 is a conditional statement, not proof of global infeasibility. Additional quality budgets (5 s or 8 s) are offline; not a claim of jointly achieving feasibility and improvement within the original 5 s.

## Scientific interpretation and priorities

- Adaptive direction selection by static terminal pressure is insufficient. A certified separator gives a necessary event ordering, not an optimal route/timing policy. To move beyond scalar score, derive *local event-window witnesses* including which moving primitive, wait or permanent goal blocks which candidate; use alternative spatial routes or temporarily reassign parking when the selected route combination cannot meet its event orders.
- The new first-pass budget allocation removes a previously hidden coverage defect. However, after every demand receives an attempt, high-density completion still fails. This is evidence against a sole starvation explanation (not proof of physical infeasibility). Separate actual search exhaustion, timeout or unresolved fixed-route incompatibility. N80/N100 must be assessed on full strict success, not coverage.
- Quality improvement and feasibility search remain separate. Individual/paired waiting compression reduced accumulated completion times but the slowest agents stayed at H. One-tick closure demonstrates local collective retiming can shorten one parent's physical schedule, but candidate-library coverage limits gains. Next: extract minimal conflicting event subsets with adaptable local horizon, alternative spatial donors, and full compatibility repair. Do not claim novelty over existing scheduling / MAPF methods until equal-budget and literature comparison is complete.
- Preserve old and new mechanisms as opt-in; formal SWEVO campaign remains closed. No core Path Relinking credit without a matched comparison. No change to original V39/V41 results or success conditions.

## Reproduction

Repo root: `python -m pip install -r requirements-experimental.txt`, then `bash scripts/experimental/build_kernels.sh`. Use `export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0`.

```bash
python -m pytest -q tests scripts/experimental/v49/test_schedule.py scripts/experimental/v50/test_v50.py
python scripts/experimental/v50/run_pair.py --out outputs/v50/repro_fresh --modes v47,v49mixed,v50_budget results/v50_checkpoint/fresh_inputs/Narrow_N50_*.npz results/v50_checkpoint/fresh_inputs/Narrow_N80_*.npz results/v50_checkpoint/fresh_inputs/Narrow_N100_*.npz
# The five exact parent trajectories are in the incremental private checkpoint / V49 original checkpoint.
python scripts/experimental/v50/wait_compression.py INSTANCE.npz PARENT.npz OUTPUT.npz --budget 5
python scripts/experimental/v50/closure_compression.py INSTANCE.npz PARENT.npz OUTPUT.npz --budget 8 --rich
python scripts/experimental/v47/audit_horizon.py INSTANCE.npz OUTPUT.npz
```

Run batches sequentially with no competing tests/benchmarks. Historical development protocol snapshots are retained with exact SHA256 (all historical protocol source hashes rechecked). The compact CSV files reflect the raw results without relabeling. Full raw logs and trajectories are preserved separately in the V50 incremental checkpoint.

## Recorded end-to-end development and independent experiments

| Batch | Mode | Strict successful / total |
|---|---|---:|
| dev_pair_a | v49mixed | 2/5 |
| dev_pair_a | v50_adaptive | 0/5 |
| dev_pair_a | v50_coverage | 0/5 |
| cache_pair | v49mixed | 2/4 |
| cache_pair | v50_cached | 2/4 |
| causal_pair | v50_cached | 1/4 |
| causal_pair | v50_causal | 1/4 |
| budget_pair | v47 | 0/3 |
| budget_pair | v50_cached | 0/3 |
| budget_pair | v50_budget | 1/3 |
| fresh_pair | v47 | 0/6 |
| fresh_pair | v49mixed | 0/6 |
| fresh_pair | v50_budget | 1/6 |

Fresh frozen pilot: four N50, one N80 and one N100, generated **after** source freeze. All six are independent of the development cases, one algorithm seed.

| Instance | V47 | V49 mixed | V50 budget | V50 first attempts |
|---|---|---|---|---:|
| Narrow_N50_i20011 | FAIL (49/50) | FAIL (48/50) | **3.138s PASS** | 50 |
| Narrow_N50_i20012 | FAIL (44/50) | FAIL (43/50) | FAIL (46/50) | 50 |
| Narrow_N50_i20013 | FAIL (48/50) | FAIL (46/50) | FAIL (47/50) | 50 |
| Narrow_N50_i20014 | FAIL (48/50) | FAIL (47/50) | FAIL (47/50) | 50 |
| Narrow_N80_i20011 | FAIL (62/80) | FAIL (54/80) | FAIL (48/80) | 80 |
| Narrow_N100_i20011 | FAIL (53/100) | FAIL (26/100) | FAIL (52/100) | 100 |

One genuinely new strict solution (i20011): V50 3.138 s, original 51.25 s cap, makespan 51.22 s, total path length 539.26 m; both controls failed. Independent audit passed all constraints. N50 V50 1/4 vs both controls 0/4; high-density all 0/2. The sample is a pilot, not generalizable superiority. V50 still consumes the entire cap on both new successes; do not claim quality improvement in the same 5 s feasibility pipeline.

## Offline quality diagnostics (separate budget, already feasible parents)

| Instance | Arrival sum before (s) | Single after (s) | Pair after (s) | Closure physical finish (s) | Rich closure physical finish (s) |
|---|---:|---:|---:|---:|---:|
| Narrow_N50_i18001 | 1843.00 | 1691.00 | 1691.00 | 51.25 | 51.25 |
| Narrow_N50_i19001 | 1838.50 | 1829.75 | 1829.00 | 51.25 | 51.25 |
| Narrow_N50_i19011 | 1830.50 | 1797.50 | 1799.25 | 51.00 | 51.00 |
| Narrow_N50_i19013 | 1927.50 | 1902.75 | 1903.50 | 51.25 | 51.25 |
| Narrow_N50_i19015 | 1977.50 | 1943.50 | 1898.00 | 51.25 | 51.25 |

All 20 quality-stage outputs had passing in-process strict audits. All **20/20** also passed a fresh independent `audit_horizon.py` subprocess (FCL, primitive reconstruction, geometry, kinematics, endpoints and original horizon). Cumulative primitive arrival sum is not identical to existing SoC (path length in metres). The five parents are selected successes, not independently drawn performance samples; paired vs single wait compression has no uniform advantage.

## Regression and decision

Full regression: **173 passed, 13 warnings in 43.13s**, including four V50 targeted tests. All 58 end-to-end records and 20 offline quality records retained. Original V49 research source hashes were not altered; all protocol source SHA256 values (including reconstructed byte-identical earlier V50 source snapshots) verified.

Decision: **retain V49 on main; publish V50 as an opt-in research branch**. Budget-aware coverage shows a real new strict solution and removes the incomplete-first-pass bottleneck, but does not establish high-density scalability, overall superiority, or scientific novelty. Continue with event-specific blocker extraction and coupled route/parking/direction repair rather than tuning the broad pressure score.
