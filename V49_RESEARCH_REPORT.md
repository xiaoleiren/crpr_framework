# CR-PR V49 research checkpoint — 2026-12-27
**Status: experimental. Not a submission-ready algorithm; no GitHub main change.**
V49 follows the saved V48 checkpoint. All physical parameters, instance hashes,
the original motion horizon, independent FCL and continuous-time certificates
are retained. All unsuccessful paths and experiments are kept as diagnostics.
No historical V39 data have been changed and no formal experiment campaign was run.

## 1. What was actually broken through
On Narrow N50 i18001, V47 and V48 repeatedly failed to complete all robots.
V49's independent dense joint-state search used a 0.5 m roadmap representation
(with legal capacity-aware lane points), bounded multi-seed search, and
fine-tick common-duration compression. The externally timed development
comparison: V47 49/50, 4.257 s, failure; V49 50/50, 1.755 s,
independent strict audit passed. Fine motion duration 43.62 s
(51.25 s limit), makespan measured by the existing endpoint-arrival metric
43.59 s, zero endpoint error, zero obstacle hits and robot collision pairs.
The successful internal seed was 26 in a fixed ordered seed sweep,
not a claim that a single stochastic draw is reliable.

A second, more promising mechanism is **mixed earliest/latest reservation
repair**. For every fourth low-level request, reverse the fixed reservations
over the SAME physical horizon H, solve the reversed problem, then reverse the
result back. Start wait in forward time is explicit; permanent goal occupancy
in forward time maps to the appropriate start occupancy in reverse time.
This is NOT the old attempt to run the entire problem backward. It creates
complementary timing candidates while preserving the frozen neighbors:
forward search tends toward early arrival, reverse search tends toward late
departure/arrival. The forward/backward mix is heuristic; it does not prove
completeness. Stage-wise archive selection and optional temporal variants
are also implemented.

On the previously failed i18001 and i19001, actual external matched
archive-with-mix and archive-without-mix runs are preserved in
outputs/v49/mixed_fixed. The mixed method returned complete, strictly
audited trajectories for both; the no-mix control failed. These are
development comparisons, not independent generalization estimates,
because the same instances influenced mechanism selection.

## 2. Exact timing diagnosis, NOT a continuous-space infeasibility proof
For fixed spatial routes with analytic rest-to-rest primitives, each movement
has integer departure variable s and fixed minimum duration d, with
s(k+1) >= s(k)+d(k). Initial, intermediate, and terminal waiting are explicit
occupancy intervals. Candidate move pairs are spatially screened; the native
offset kernel computes invalid integer relative departure offsets via the
inflated fine-sampled chord certificate. Moving vs waiting-point collision
ranges are obtained from the inverse monotone trapezoidal primitive.
Wait-wait conflicts use ordered occupancy intervals. CP-SAT solves the
joint disjunctive constraints. The solver may return INFEASIBLE, UNKNOWN,
or FEASIBLE/OPTIMAL. INFEASIBLE refers ONLY to this specified finite route,
duration, integer time, conservative collision model. It says nothing about
all physical continuous-space paths. A sufficient assumption core identifies
a subset of agents whose modeled routes cannot jointly be scheduled.

Narrow N50 i18001 static fixed routes at penalty 12 yielded an INFEASIBLE
core [0,11], and the partial-seed locked-neighbor model yielded core [20,33].
Other route sets and repeated candidate rerouting remained infeasible.
The 25 s core-guided experiment did not complete all robots. The results
refute the idea that simply solving event ordering over arbitrary fixed
routes is enough; they do not refute all temporal scheduling. Each of the
negative strategies is preserved. No production algorithm claims new CP
or branch-and-bound theory.

## 3. Candidate archive and route compatibility model
Retain timed single-agent candidates (including those from rejected greedy
repairs). For each pair of different owners, the conservative native continuous
pair test creates a Boolean incompatibility. Choose at most one per robot and
maximize coverage with CP-SAT; only a fully verified assignment counts as
success. OPTIMAL bounds refer ONLY to the current finite archive. A pool
with all 50 robot owners and 189 candidate columns reached at most 48 selected
in one development run. The archived-candidate/constraint mechanism alone
has not demonstrated a reproducible improvement, and must not be credited
for success where only greedy mixed-direction repair was operative.

## 4. Evaluation rules
- Identical frozen starts, goals, map, r=0.3 m, v_max=1 m/s,
  a_max=2 m/s^2, dt=0.01 s and original motion horizon.
- 5 s external single-worker budget includes process startup, import,
  graph, search, online validation, trajectory serialization, exit.
  Independent audit is performed afterward and cannot rescue timeouts.
- One algorithm seed (0) per independent instance. Internal trials count
  in the same compute budget and are NOT independent replications.
- A strict success requires correct full endpoints, obstacle/robot swept
  geometry, FCL, speed, acceleration, continuous pair certificate,
  primitive reconstruction, original motion horizon, and external deadline.
- Partial planning is explicitly failure. Development seed sweeps,
  longer-budget diagnostics, and conditional best outcomes are not
  formal statistics.
- Initial dense portfolio comparison and mixed-direction comparison are
  separate experiments. The first 6 fresh instances were already inspected
  before making the mixed-direction variant; they are now development cases
  for mixed-direction research. The second fresh batch i19011–i19016 was
  generated after freezing the tested mixed/no-mix policies.
- New experimental scripts and code revisions are recorded separately.
  Some exploratory runs were interrupted/failed due to imports or aliasing:
  raw logs retain these; they are not successful runs.

## 5. Reproduce
Dependencies: OR-Tools 9.15.6755 in addition to existing numpy/scipy/python-fcl.
From crpr_framework:
```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -shared -fPIC -std=c++17 scripts/experimental/v49/offset_kernel.cpp -o scripts/experimental/v49/offset_kernel.so
g++ -O3 -shared -fPIC -std=c++17 scripts/experimental/v49/aged_joint.cpp -o scripts/experimental/v49/aged_joint.so
g++ -O3 -shared -fPIC -std=c++17 scripts/experimental/v49/joint_shortcut.cpp -o scripts/experimental/v49/joint_shortcut_kernel.so
python -m pytest -q scripts/experimental/v49/test_schedule.py
python scripts/experimental/v49/run_pair.py --out outputs/v49/repro_fixed --modes v47,v49,v49mixed,v49archive outputs/v48/frozen_inputs/Narrow_N50_i18001.npz
python scripts/experimental/v49/run_pair.py --out outputs/v49/repro_mixed --modes v47,v49mixed,v49archive outputs/v49/frozen_mixed/*.npz
```
Each output directory must be new; the runner refuses overwrites.
Full raw output includes per-instance JSONL with process command, times,
worker status, independent audit, successful trajectory, and failure data.

## 6. What remains before SWEVO
1. High-density Narrow N80/N100: robust full solutions under unchanged
   horizon and budget remain a mandatory stop gate.
2. Independent statistical evidence: do not select by tuned development
   cases; if mixed direction wins, freeze mechanism and repeat on new
   instances/algorithm seeds. Separate timing and quality trade-offs;
   reverse-origin paths may arrive close to the original horizon.
3. Scientific contribution: demonstrate the mixed-direction strategy
   against forward-only and reverse-only, random matched choices, and
   no-archive. Show causal gains in conflict repair vs generic restarts.
   The current result does not establish novelty over published planning.
4. Baselines: original V41 native integrations require fair endpoint,
   continuous-vs-lattice, timing, physical-constraint and CPU protocols.
   Do not mix old V39 numbers or use relaxed solutions as strict metrics.
5. Research positioning: V47/V49 are bounded configuration/planning methods,
   not enough evidence to claim Path Relinking as a contribution.
   Retain only mechanisms supported by fair ablations; reassess journal
   scope and title if evolutionary contribution is not established.
6. Complete reviewer responses and manuscript data rewrite only after
   these gates. No large formal 1200/3900/4800-run experiment yet.

## 7. Frozen evaluation tables and regression results
The following tables are generated from saved raw records at task completion.

### Mechanistic interpretation and bounded claim
Time reversal on a fixed continuous reservation set is a bijection:
q_rev(t)=q(H-t), v_rev(t)=-v(H-t), a_rev(t)=a(H-t).
The disc geometry and speed/acceleration magnitude bounds are unchanged,
and a reversed trajectory maps back to the same feasible set. Hence the
two directions do not enlarge the mathematical feasible set of a fixed
reservation problem. They change the *search preference* under limited
time and the selected path/time representative used by later repairs.
Early-arrival forward candidates and late-departure reverse candidates
can conflict differently with as-yet unplanned robot requests. This
is a heuristic scheduling diversification result, not a new proof
of completeness or first invention of bidirectional planning.
The exact transformation was implemented with common-horizon padding
of fixed routes, reverse mapping to original graph indices, and
explicit initial wait in the returned forward route.

## 8. Complete externally timed comparisons

### fixed_pair

| Instance | Method | Strict success | Wall seconds | Planned | Selection | Makespan seconds | Path length m | Primitive ticks |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Narrow_N50_i18001 | v47 | False | 4.257 | 49 | reservation_fallback | — | — | — |
| Narrow_N50_i18001 | v49 | True | 1.755 | — | dense_joint_seed | 43.59 | 794.48 | 4362 |
| Narrow_N50_i18002 | v49 | True | 0.956 | — | dense_joint_seed | 46.0 | 785.39 | 4603 |
| Narrow_N50_i18002 | v47 | True | 1.845 | 50 | reservation_fallback | 47.97 | 473.21 | 4800 |
| Narrow_N50_i18003 | v47 | True | 2.336 | 50 | reservation_fallback | 49.22 | 493.38 | 4925 |
| Narrow_N50_i18003 | v49 | True | 3.459 | 50 | v47_fallback | 49.22 | 493.38 | 4925 |
| Narrow_N80_i18001 | v49 | False | 4.066 | 58 | v47_fallback | — | — | — |
| Narrow_N80_i18001 | v47 | False | 4.021 | 58 | reservation_fallback | — | — | — |
| Narrow_N100_i18001 | v47 | False | 4.012 | 63 | reservation_fallback | — | — | — |
| Narrow_N100_i18001 | v49 | False | 4.061 | 63 | v47_fallback | — | — | — |

### fresh_pair

| Instance | Method | Strict success | Wall seconds | Planned | Selection | Makespan seconds | Path length m | Primitive ticks |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Narrow_N50_i19001 | v47 | False | 4.272 | 49 | reservation_fallback | — | — | — |
| Narrow_N50_i19001 | v49 | False | 4.322 | 47 | v47_fallback | — | — | — |
| Narrow_N50_i19002 | v49 | False | 4.319 | 48 | v47_fallback | — | — | — |
| Narrow_N50_i19002 | v47 | False | 4.261 | 48 | reservation_fallback | — | — | — |
| Narrow_N50_i19003 | v47 | True | 3.990 | 50 | reservation_fallback | 49.97 | 546.0 | 5000 |
| Narrow_N50_i19003 | v49 | False | 4.331 | 49 | v47_fallback | — | — | — |
| Narrow_N50_i19004 | v49 | True | 3.213 | 50 | v47_fallback | 47.72 | 482.11 | 4775 |
| Narrow_N50_i19004 | v47 | True | 1.894 | 50 | reservation_fallback | 47.72 | 482.11 | 4775 |
| Narrow_N50_i19005 | v47 | False | 4.257 | 49 | reservation_fallback | — | — | — |
| Narrow_N50_i19005 | v49 | False | 4.317 | 49 | v47_fallback | — | — | — |
| Narrow_N50_i19006 | v49 | False | 4.317 | 49 | v47_fallback | — | — | — |
| Narrow_N50_i19006 | v47 | False | 4.260 | 49 | reservation_fallback | — | — | — |

### mixed_fixed

| Instance | Method | Strict success | Wall seconds | Planned | Selection | Makespan seconds | Path length m | Primitive ticks |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Narrow_N50_i18001 | v49mixed | True | 3.896 | 50 | — | 51.22 | 548.45 | 5125 |
| Narrow_N50_i18001 | v49archive | False | 4.313 | 48 | — | — | — | — |
| Narrow_N50_i19001 | v49archive | False | 4.311 | 47 | — | — | — | — |
| Narrow_N50_i19001 | v49mixed | True | 1.501 | 50 | — | 51.22 | 509.9 | 5125 |
| Narrow_N80_i18001 | v49mixed | False | 3.841 | 56 | — | — | — | — |
| Narrow_N80_i18001 | v49archive | False | 3.950 | 57 | — | — | — | — |
| Narrow_N100_i18001 | v49archive | False | 3.885 | 61 | — | — | — | — |
| Narrow_N100_i18001 | v49mixed | False | 3.844 | 60 | — | — | — | — |

### mixed_fresh

| Instance | Method | Strict success | Wall seconds | Planned | Selection | Makespan seconds | Path length m | Primitive ticks |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Narrow_N50_i19011 | v47 | False | 4.263 | 48 | reservation_fallback | — | — | — |
| Narrow_N50_i19011 | v49mixed | True | 4.117 | 50 | — | 51.22 | 567.71 | 5125 |
| Narrow_N50_i19011 | v49archive | False | 4.226 | 48 | — | — | — | — |
| Narrow_N50_i19012 | v49archive | False | 4.201 | 49 | — | — | — | — |
| Narrow_N50_i19012 | v49mixed | False | 4.240 | 45 | — | — | — | — |
| Narrow_N50_i19012 | v47 | True | 3.968 | 50 | reservation_fallback | 43.47 | 572.77 | 4350 |
| Narrow_N50_i19013 | v47 | False | 4.270 | 47 | reservation_fallback | — | — | — |
| Narrow_N50_i19013 | v49mixed | True | 1.566 | 50 | — | 51.22 | 533.24 | 5125 |
| Narrow_N50_i19013 | v49archive | False | 4.309 | 47 | — | — | — | — |
| Narrow_N50_i19014 | v49archive | False | 4.202 | 49 | — | — | — | — |
| Narrow_N50_i19014 | v49mixed | False | 4.234 | 49 | — | — | — | — |
| Narrow_N50_i19014 | v47 | False | 4.273 | 49 | reservation_fallback | — | — | — |
| Narrow_N50_i19015 | v47 | False | 4.277 | 48 | reservation_fallback | — | — | — |
| Narrow_N50_i19015 | v49mixed | True | 3.954 | 50 | — | 51.22 | 628.14 | 5125 |
| Narrow_N50_i19015 | v49archive | False | 4.242 | 49 | — | — | — | — |
| Narrow_N50_i19016 | v49archive | False | 4.317 | 46 | — | — | — | — |
| Narrow_N50_i19016 | v49mixed | False | 4.239 | 48 | — | — | — | — |
| Narrow_N50_i19016 | v47 | False | 4.277 | 46 | reservation_fallback | — | — | — |

### lean_ablation

| Instance | Method | Strict success | Wall seconds | Planned | Selection | Makespan seconds | Path length m | Primitive ticks |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Narrow_N50_i18001 | v49mixed_only | False | 4.287 | 49 | — | — | — | — |
| Narrow_N50_i19001 | v49mixed_only | True | 1.623 | 50 | — | 51.22 | 509.9 | 5125 |
| Narrow_N50_i19011 | v49mixed_only | False | 4.300 | 48 | — | — | — | — |
| Narrow_N50_i19015 | v49mixed_only | False | 4.295 | 49 | — | — | — | — |

### Decision
Dense-joint V49 improved the 5 previously investigated frozen cases
(3/5 vs 2/5) but regressed on six fresh N50 cases (1/6 vs 2/6).
It is NOT approved as a replacement for V47. Its one new strict solution
is real, independently certified, and reproducible by the stated command.

Mixed temporal repair: on the frozen second batch, V47 1/6,
archive without mix 0/6, archive with mix 3/6. Three new strict successes
and one V47-success/mix-failure discordance, with 2 joint failures.
This is a positive pilot, NOT statistically conclusive superiority.
All five externally certified mixed successes across fixed and fresh
development phases end at the exact original motion horizon of 51.25 s;
the current endpoint-arrival metric reports 51.22 s. This is a substantive
cost-quality limitation. The lean mixed-only ablation was successful on
1/4 deliberately selected mixed-pipeline successes. Because those were
post-hoc selected and the pipeline changes both archive and search phase
schedule, this does not isolate the contribution of exact composition.

The new mechanism is thus the recommended V50 research branch, not
an immediate release as the default algorithm. Preserve V47 for
stable non-Narrow workloads; do not claim the N80/N100 problem solved.
The exact CP fixed-route scheduler, archive pooling, age-priority
joint search and configuration shortcuts are research prototypes.
The two-worker diagnostic wrapper is exploratory code only, NOT tested
or part of the main single-worker experiment protocol.
No source under V44, V47, V48 or src was altered: compared 69 source/binary
files with V48 checkpoint, all hashes matched. The frozen runner for the
first dense trials later gained CLI modes for new ablation experiments;
the tested dense solver and previous implementations were unchanged.

## 9. Regression
Full regression: **169 passed**, 13 warnings in 24.91 s,
including 9 new V49 tests (fixed-route crossing, swap-with/without refuge,
permanent block, convoy, assumption core, 832 randomized offset comparisons,
reverse reservation, archive selection). Existing source and prior tests
remain unchanged. The old native collision implementation and independent
audit were not weakened. Pytest log is in outputs/v49/pytest_full.txt.
