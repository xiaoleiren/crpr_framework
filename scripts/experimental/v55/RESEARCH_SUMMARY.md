# V55 research checkpoint — feasibility before speed

Date: 2026-12-28. This is an experimental branch, not a replacement for
`main` or the V51 performance baseline. The full private inputs, trajectories,
raw logs and reports are retained separately; the tables below summarize the
observed pilot outcomes and are not a public benchmark artifact or a
statistical comparison.

## Problem and method

V53 showed that individual realizability of room fragments is insufficient
for joint realizability. V54 established, within its finite fixed-geometry
timing model, that even pairwise retimability does not guarantee a common
global timed solution. The V55 strategy instead constructs a complete,
collision-free relaxed-horizon witness with every robot physically present,
then compresses it through transactional multi-owner timed route replacement
on the unchanged roadmap. Temporary parking and yielding are permitted; goal
ownership is unchanged. Final goal occupancy is permanent. This is heuristic
sequential generation with variable ordering inside a jointly checked
transaction, not an exact joint CP-SAT solver or a completeness guarantee.

For the Narrow experiments, radius = 0.3 m, maximum speed = 1 m/s,
maximum acceleration = 2 m/s², fine time step = 0.01 s, search tick = 0.25 s,
and original continuous motion horizon H = 51.25 s. A strict success requires
all robots at their own final goal, analytic primitive and endpoint checks,
online geometry, dynamics and FCL checks, swept collision certification,
the original H, a return within the specified wall budget and independent
external audit. A longer collision-free construction witness is diagnostic
only. Cold wall time includes startup, graph generation, search, validation
and trajectory output; external audit does not rescue a late return.

## Key observed evidence

Same complete preloaded witness on the difficult N60 development case:

| Variant | Final primitive makespan (s) | End-tick sum in seconds | Solver + online checks (wall s) | Strict within H |
|---|---:|---:|---:|---|
| Initial witness | 405.25 | 12743.25 | construction separately, approximately 9.79 | No |
| Single-owner replacement | 340.00 | 3768.00 | 149.355 | No |
| Nominal conflict-guided multi-owner replacement | 50.50 | 1977.75 | 130.143 | Yes |
| Random multi-owner replacement | 50.25 | 2234.50 | 113.471 | Yes |

Guided was discovered under a 300-second configured cap, stopping at its
first qualifying solution before 150 seconds; the other two ran under
150-second caps. The common comparison is success by 150 seconds, not
preregistered equal iterations or a statistically significant runtime claim.
The guided policy did not establish independent superiority over random.
Warm-start times exclude the witness construction and must not be compared
as end-to-end against cold V51.

Cold-start, same-roadmap, original-H, single-seed, 150-second wall-cap
pilot (development case A, two independently frozen new generator cases B/C):

| Case | V55 wall s / primitive makespan s | V51 release staggered wall s / primitive makespan s |
|---|---|---|
| A, N60 | 145.459 / 50.75, strict success | 149.397 / no strict solution (59/60 partial) |
| B, N60 | 42.454 / 51.25, strict success | 7.219 / 51.25, strict success |
| C, N60 | 71.940 / 50.50, strict success | 7.220 / 51.25, strict success |

V55: 3/3; V51: 2/3. The two new cases were frozen before validation,
and the random V55 policy was selected on the development case. Both
methods solved the new cases, and V51 was substantially faster on them.
These are three instances, not a population-level success-rate estimate.

Cold-start, original 5-second cap on one N40 and the three N60 cases:
V55 0/4 strict successes, V51 1/4 (case C); on the N60 subset,
0/3 vs 1/3. V55 is therefore a feasibility/rescue research result,
not an online speed breakthrough. No V55 N80/N100 strict solution claimed.
V51 remains the performance baseline.

All five V55 successful N60 trajectories (two warm, three cold)
passed the original horizon and independent audit. Both the initial
long witness and the single-owner compression result passed physical
audit but exceeded H. Full local regression: 202 tests passed,
13 warnings (six new V55 fixtures). This is a local test report,
not a GitHub CI result.

## Structural clues from the two audited warm-start solutions

- All 60 movement-edge sequences differ from the previous fixed geometry;
  this does not mean all 60 changes are mathematically necessary.
- 8 and 3 owners, respectively, visit their own goal and leave before
  final stable arrival. The model permits that; permanent occupancy
  starts at the final stable arrival.
- The solutions have no extra gate crossings (23 and 27 per gate).
  Direction-sequence changes at the gate midlines were 4/4 and 3/4,
  respectively. A fixed single reversal cannot represent either of these
  particular solutions, not a proof that all solutions need more reversals.
- Goal-disc contact analysis found 509 and 569 directed goal-owner/passing-
  owner associations; 59 and 58 goals experience at least one such contact.
  For 23 and 21 goals, respectively, the final primitive ends within one
  second of the end of the last hypothetical stationary-goal contact
  interval. These contacts are not actual trajectory collisions or globally
  valid cuts; they suggest terminal-release-aware neighborhood selection.

## Next gate

Keep the complete-witness invariant, use the strong V51 baseline as a
foundation, reduce time to first complete compatible witness and reduce
the number of low-level queries during compression. Test terminal-release
dependency neighborhoods against random multi-owner and singleton controls,
with matched budgets and frozen instances; first target 25/10 s cold
budgets, then 5 s. Do not imply novelty over existing LNS literature or
submission readiness until independent mechanism gains, generalization,
fair SOTA comparisons and a manuscript/implementation consistency audit
are established.

Reproduction commands and test entrypoints: [README.md](README.md).
