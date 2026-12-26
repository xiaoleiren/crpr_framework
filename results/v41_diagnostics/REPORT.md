# V41 native baseline and FCL engineering diagnostics

All observations are real, small diagnostics, not formal experimental results.
No formal profile ran. The repository's current implementation hash is
`d0a5bacde9efade8951236578621ffb8dc3c36b8f7132b6850b62ac0223ac614`.
Python regression suite: **106 passed, 13 dependency deprecation warnings**.
All six pinned author-code native binaries were built and invoked. The
historical prior FCL logs and v39 reported numbers remain unchanged.

## Final-source verified smoke (N=2, one shared lattice instance)

| Method | Geometry + endpoints within 5 s | Strict v/a | End-to-end ms |
|---|---:|---:|---:|
| CR-PR (FCL) | 1/1 | 0/1 | 697.70 |
| CBSH2-RTC | 1/1 | 0/1 | 219.78 |
| EECBS | 1/1 | 0/1 | 182.47 |
| LaCAM | 1/1 | 0/1 | 289.11 |
| CCBS | 1/1 | 0/1 | 428.94 |
| MAPF-LNS2 | 1/1 | 0/1 | 4568.57 |
| ISS-MAPF-LNS | 1/1 | 0/1 | 4547.65 |

ISS emitted ISS_ML_PREDICTION_OK candidates=30 and 172741 LNS iterations.
MAPF-LNS2 emitted 130964 iterations (not initialization only).
Separate continuous smoke: CR-PR and CCBS 1/1 each, strict 0/1 each.
CCBS corrected native-action and uniform-resampled geometry passed. These
single observations are integration evidence only, not speed rankings.
The prior uncorrected CCBS run had approximately 0.169 m of overlap because
four radius references were hardcoded; correction is documented in installer.

## Pilot A: corrected physically safe lattice

One independent case per map and density (N=20,50,100), seed 0; 9 per method,
63 attempts. This stage preceded the final validator and ISS wall accounting.
Do not treat it as benchmark of the final binary/config.

| Method | Physical geometric+endpoint successes | Strict successes | Timeout | Native failure | CR-PR init failure |
|---|---:|---:|---:|---:|---:|
| CR-PR | 0/9 | 0/9 | 7 | 0 | 2 |
| CBSH2-RTC | 3/9 | 0/9 | 6 | 0 | 0 |
| EECBS | 6/9 | 0/9 | 2 | 1 | 0 |
| LaCAM | 5/9 | 0/9 | 4 | 0 | 0 |
| CCBS | 1/9 | 0/9 | 2 | 6 | 0 |
| MAPF-LNS2 | 1/9 | 0/9 | 7 | 1 | 0 |
| ISS-MAPF-LNS | 1/9 | 0/9 | 7 | 1 | 0 |

ISS inference completed in 6/9; 3 native solutions were returned but only 1
passed the complete 5 s physical gate. Native grid paths in the corrected
lattice do not exhibit the previous corner-collision artifact. All native
strict successes remain zero. In continuous domain, pilot A CR-PR 0/9 (8
timeouts and one initialization failure); CCBS 1/9. These are distinct instances,
not a pooled comparison with the lattice.

The initial 0.61 m lattice diagnosis is separately preserved, including
partial rows from interruption due to a non-atomic worker JSON write
(subsequently fixed). It is not a fair physical grid planning protocol and
not used in the summary comparisons.

## Candidate B and final learning-specific timing corrections

B introduced editable-prefix target selection and best-pass local repair,
and faster equivalent final validation. On the same three N20 continuous
cases CR-PR remained 0/3, CCBS 1/3. On the physically safe lattice CR-PR
0/3, CBSH2-RTC 2/3, EECBS 3/3, LaCAM 2/3, CCBS 0/3, MAPF-LNS2 2/3,
ISS 1/3, all strict 0. At N50 MAPF-LNS2 1/3 and ISS 0/3. These are
diagnostics, not comparative evidence with adequate statistical sample.

The ISS final patched learned comparator is evaluated using the exact
frozen 30-candidate pretrained model. On N20, one run with batched
validation obtained 3/3 within 5 s (4.643, 4.958, 4.791 s). After the
integer-coordinate dtype fix, a repeat with the exact final source yielded:

| Map | N | Inference | Returned native/geometry-valid path | End-to-end s | Counted success |
|---|---:|---:|---|---:|---:|
| Narrow | 20 | 30 candidates | yes | 4.62748 | yes |
| Office | 20 | 30 candidates | yes | 5.05775 | no: timeout |
| Warehouse | 20 | 30 candidates | yes | 4.64440 | yes |
| Narrow | 50 | incomplete | no | 4.54771 | no: initial solution failure |
| Office | 50 | 30 candidates | yes | 5.88620 | no: timeout |
| Warehouse | 50 | 30 candidates | yes | 5.16432 | no: timeout |

N50 rows share the final implementation hash; all strict flags false. The
N20 3/3 then 2/3 repeat demonstrates near-deadline variability, not a
statistical confidence interval and not independent instances. Office N50
validation took 0.927 s, Warehouse 0.318 s. Native output that fails the
5 s complete pipeline is not counted as success. Final N2 proof and N20/50
rows are in verified_current and batched_validation. Report native return,
inference and full-pipeline success as distinct metrics. No further tuning
to force benchmark success was performed.

## Historical v39 mismatch and gate

V39 reported 85–99.8% geometric success; prior FCL reconstruction achieved
1/24 in follow-up (already feasible warm start, strict 0/24). In this
revision A 0/9 continuous and B 0/3 matched low-density continuous. A
controlled two-agent test with spare horizon does show conflict-to-feasible
local repair including strict validation, but is not a realistic benchmark.
No evidence supports repeating the v39 performance claims as V41 results.
Likely contributing implementation differences include reconstructed maps and
corpus, absolute end-to-end scope, signed/swept objective, fixed-arrival
kinematic filter, FCL verification and candidate scheduling; their isolated
effects are not established. Preserve the old evidence, diagnose core
algorithm performance and recover original artifact if possible. Do not
start the full formal matrix or assert rerun superiority.

## Files and reproducibility

- `summary.csv`: per-stage counts (not merged across phases).
- `protocol.json` and `raw_runs.csv`: stage evidence, paths redacted to
  repository-relative or placeholder; protocol hash from actual run retained.
  A/B and intermediate builds have different source hashes, not exact final
  implementation; the final named runs match the source hash above.
- `final_build_manifest.redacted.json`: pins, binary/model and source diff hashes.
- `environment.json`, `pytest_summary.txt`: execution environment and tests.
- Original NPZ trajectories, frozen instance files, raw per-trial JSON, exact
  manifests, protocols and build logs are in private evidence archive.
