# CR-PR V48 experimental research checkpoint — 2026-12-27

**Decision:** retain the V47 portfolio as the default. V48 is a research checkpoint, not a submission-ready or superiority-proven release. No GitHub main modification, no formal large campaign, no map, endpoint, radius, speed, acceleration, dt, original motion-horizon, or success-criterion relaxation in strict comparisons. Only the explicit horizon diagnostic uses the relaxed horizon and never counts as a strict success.

## 1. Core finding: continuous terminal cut certificates

For a wall spanning a bounded room except a single rectangular gap, at a cross-section interior to that wall, the admissible disc-centre positions form segment S=[u,v] after eroding the gap by radius r. If a stationary blocker p satisfies max(||p-u||,||p-v||) < 2r, convexity of distance gives ||p-q|| < 2r for every q in S. Any continuous path with endpoints on opposite sides of this section must cross it. The certificate implementation checks both wall portions reach the environment boundary, uses strict positive clearance margin, and applies only to this rectangle geometry. It does **not** prove global infeasibility.

For old Narrow N100 i11000, four permanent goal discs (20,76,85,91) physically block a full section, inducing 44,43,42,43 required other-agent crossing demands, respectively. Two start discs give 43 and 45 mandatory crossing relations after first departure. The previous 93-robot SCC is a graph/robot-priority diagnostic, not proof of a physically impossible cycle. The continuous certificate provides actual local event precedence instead.

The necessary event graph uses each first departure, first crossing of an intervening section, and permanent final arrival. Along each axis the first crossing order is fixed by the endpoints. Crossings before permanent occupation / after departure are necessary constraints. Additional time lower bounds use maximum speed and the minimum motion-from-rest time needed to move the strict blocking margin. The old N100 graph has 461 event nodes, 687 directed edges and 260 certificate-induced precedence records; it is acyclic, with longest necessary lower bound 17.9565s versus 51.25s original cap. This is a relaxation omitting headways, workspace occupancy, kinetic synchronization and other collisions; acyclicity / the bound **do not imply** feasibility. The other two old N100 instances likewise have acyclic necessary event graphs. This distinguishes global robot ordering from event-level precedence.

Code: `cut_certificate.py`, `event_lower_bound.py`, `audit_event_constraints.py`. All successful archived trajectories also pass the sampled necessary-event bracket audit (942 relationships across 15 output records; repeated runs are not independent instances). All have the previous independent analytic primitive, FCL, fine conservative continuous pair, endpoint, velocity, acceleration and original-horizon audits.

## 2. Implemented and investigated

| Mechanism | Status/observed outcome |
|---|---|
| Straight portal-transit macros | Added legal centerline approach/exit positions and long rest-to-rest transit edges. Old N50 complete in 1.924s, old N100 only 66/100. |
| Portal-targeted express edges | Connect original terminals selectively to portal berths if original exact geometry allows. Old N100 68/100; no full solution. |
| Delayed permanent terminal admission | Fixed latest-stage release made old N50 49/50 rather than complete; not default. |
| Directional event windows | Native SIPP uses allowed departure intervals based on analytic crossing times. Single fixed switch schedule old N50 47/50, old N100 60/100; not default. |
| Temporary parking, then final docking | Berth selection checks reachable geometry with other goals held; native arbitrary start tick and endpoint plus strict suffix repair. Old N50 full 3.329s; first N100 JSON serialization bug fixed (original stderr preserved). Corrected old N100 60/100, no proven stable berth for four cut goals. |
| Joint terminal docking | Exclude other movable certified terminal goals during berth selection; bounded backtracking for suffix order. Old N50 one actual final docking, full 3.487s. Old N100 61/100, no joint berth with remaining nonmoving goals on this graph. The result does NOT prove no continuous-space berth exists. |
| Certified cut deadlines | Convert fixed terminal arrival and exact analytic section crossing offset to upper departure bounds for all affected directed edges. Reverse latest-departure propagation ignoring other movement conflicts is necessary under fixed terminal reservations. Not all causes of SIPP failure are addressed. Old N100 68/100, ordinary failed searches still dominate, no complete improvement. |
| Resource-aware destroy/rebuild LNS | Full-population initial pass before repair, certified goal-owner removal, bounded downhill acceptance and retained best, archive restarts. Old N50 complete 1.816s development observation; old N100 61/100. No independent evidence of benefit. |

Partial planned routes / provisional parking routes are NEVER successes. Parking prefix counts and actual final goal counts are distinguished in worker logs. Fixed early failures (2 initial failed JSON serialization runs) remain in raw logs excluded from scientific comparison. No new native SOTA integration or rebenchmarking (V41–47 evidence preserved). This was a deliberately focused Narrow-only development round.

## 3. Fresh independent paired pilot (isolated replay)

Six previously unused frozen Narrow instances, one algorithm seed. Identical instance hashes, 5s wall clock, original 51.25s motion horizon. Initial exploratory pair had a possible overlap with a development diagnostic near the final cell; the entire pair was repeated sequentially in `fresh_pair_isolated`, with identical strict classifications. Do not treat repeated runs as independent. The table reports isolated run.

| Instance | V47 | Cut deadline + express | Express only |
|---|---:|---:|---:|
| N50 i18001 | 49/50 fail | 49/50 fail | 48/50 fail |
| N50 i18002 | 50/50 pass, 2.024s | 50/50 pass, 1.317s | 50/50 pass, 1.429s |
| N50 i18003 | 50/50 pass, 2.194s | 49/50 fail | 49/50 fail |
| N80 i18001 | 58/80 fail | 59/80 fail | 59/80 fail |
| N80 i18002 | 62/80 fail | 64/80 fail | 64/80 fail |
| N100 i18001 | 63/100 fail | 69/100 fail | 66/100 fail |

Strict successes: V47 2/6, cut 1/6, express 1/6. One discordant negative pair, no evidence of a general gain. Common success i18002: V47 473.21m / makespan47.97s; cut 505.21m /49.97s; express 506.45m /49.97s. V47 includes its quality stage, so comparison is full-configuration, not an isolated equal-quality timing effect. Candidate cut improves partial count in N100 but cannot be reported as a solution or algorithm success-rate improvement. No reason to replace default.

## 4. Horizon diagnostics — explicitly separate

Old N100 express mode 5s/original motion cap: 68/100. 5s/2x cap: 76/100. 20s/original cap: 68/100. 20s/2x cap: 78/100. No complete trajectory in these runs; longer wall clock or relaxed motion horizon does not establish feasibility. The expanded motion horizon is a diagnostic only. This is evidence against a *sole wall-time or sole physical horizon* explanation for this planner, not a proof of the ultimate cause or impossible instance.

## 5. Reproducibility and audit

72 recorded diagnostic/paired runs including the 3 explicitly flagged horizon diagnostics, 69 standard 5s runs (including the exploratory repeat and two initial serialization failures), 15 strictly successful outputs across those recorded runs. Every strictly successful output has a prior independent `audit_horizon.py` result and an additional event-constraint audit. No repeated success is counted as a new independent instance. Raw logs, source hashes (all matched current sources or preserved snapshots), original frozen instances, output trajectories, initial implementation snapshots, compilation and tests retained.

Build from repo root, first use V46/V47 instructions for retained base modules:
```bash
python -m pip install -r requirements-fcl.txt
python -m pip install pytest
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
for f in resource_kernel parking_kernel cut_kernel; do
  g++ -std=c++17 -O3 -shared -fPIC scripts/experimental/v48/$f.cpp -o scripts/experimental/v48/$f.so
done
python -m pytest -q
# clean pair (new directory)
python scripts/experimental/v48/run_cut.py --out outputs/v48/repro_pair --modes v47,cut,express outputs/v48/frozen_inputs/*.npz
# resource, parking and horizon diagnostics (not formal)
python scripts/experimental/v48/run_pair.py --out outputs/v48/repro_resources --modes resource_macro,resource_release,resource_phase,resource_nomacro outputs/v42_next/inputs/Narrow_N50_i11000.npz outputs/v42_next/inputs/Narrow_N100_i11000.npz
python scripts/experimental/v48/run_joint_parking.py --out outputs/v48/repro_docking --modes joint_parking outputs/v42_next/inputs/Narrow_N50_i11000.npz outputs/v42_next/inputs/Narrow_N100_i11000.npz
python scripts/experimental/v48/run_lns.py --out outputs/v48/repro_lns --modes resource_lns outputs/v42_next/inputs/Narrow_N100_i11000.npz
python scripts/experimental/v48/run_horizon.py outputs/v42_next/inputs/Narrow_N100_i11000.npz --out outputs/v48/repro_horizon
# explicit method selection, default still V47
python scripts/experimental/v48/solver_cli.py outputs/v48/frozen_inputs/Narrow_N50_i18002.npz --method cut --output candidate.npz
python scripts/experimental/v47/audit_horizon.py outputs/v48/frozen_inputs/Narrow_N50_i18002.npz candidate.npz
```
External runners, not the single-worker CLI, impose external hard process deadline and independent audit. Reproduction timing varies with host; avoid concurrent heavy jobs. Previous V47 / V46 archives supply historical outputs; this checkpoint includes all source files and V48 raw evidence plus necessary historical frozen inputs only. Shared libraries excluded by design; rebuild locally.

## 6. Next research gate

The negative results reveal the need for a genuine resource-event schedule rather than fixed phase constraints or independent terminal reordering. The necessary precedence graph is acyclic, but actual inter-agent crossing intervals, berth occupancy and conditional route choices are coupled. The most promising next experiment is disjunctive scheduling of alternative resource intervals (arrival, gate occupation, exit-buffer occupancy, temporary berth, final occupation), with continuous primitive-pair forbidden offset intervals. Use exact/constraint-solver oracle on small synthetic instances to localize where representation versus negotiation fails, then conflict-directed local event-order search with matched random/deterministic controls. Test early complete solution feasibility and quality separately. Do not attempt a large formal campaign before this gate. If failure remains, revise the algorithm/venue/scalability claim; do not lower the safety threshold or misrepresent V39 historical results.

**Regression:** 160/160 full tests passed, 13 warnings; 7 new V48-focused tests. See outputs/v48/pytest_full.txt and pytest_targeted.txt.
