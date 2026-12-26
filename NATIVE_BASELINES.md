# V41 native baselines: installation and experiment protocol

This supersedes the baseline section of SWEVO_REVISION.md. Historical v39 results
and prior FCL diagnostic results remain unchanged. No formal experiments have
been authorized or run in this revision.

## Installation

Linux / Ubuntu (Python 3.10+; C++ toolchain):
```bash
sudo apt install git g++ cmake libboost-all-dev libeigen3-dev
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-fcl.txt
python -m pip install lightgbm==4.6.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.baselines.install --jobs 4
python -m pytest -q
```
CMake 3.31.6 was tested here with GCC 14, Boost 1.83 and Eigen 3.4.0.
For custom dependency locations, pass --cmake-option=-DBOOST_ROOT=...,
--cmake-option=-DBOOST_LIBRARYDIR=..., --cmake-option=-DEigen3_DIR=... .
The generated local experiments/adapters_native.json must not be hand-edited
to substitute an unverified binary. It contains hashes of actual executables,
the upstream source diffs, and the ISS model and LightGBM library. Third-party
source, model/weights, and binaries stay under ignored third_party/; their
original licenses apply. The upstream pins, not a reimplementation, are used.

| Algorithm | Original implementation | Pinned revision | Configuration |
|---|---|---|---|
| CBSH2-RTC | Jiaoyang-Li/CBSH2-RTC | a834df1e16c1668a677b68fef6699371c4233d33 | optimal, WDG + symmetry, seed 0 |
| EECBS | Jiaoyang-Li/EECBS | 06ec70585dc4ad73177580a4ef91138335fd4d24 | EES, w=1.5 (matches historical ECBS setting); seed fixed |
| LaCAM | Kei18/lacam | 0a679a1b4ed0a7ff9a0d400ed72635ec31253f7b | original LaCAM, seeded; integer internal cutoff with external cutoff |
| CCBS | PathPlanning/Continuous-CBS | b8f45e166cf39ee7e8e06f0bfe4fbab0dee68932 | roadmap, DS+PC, HLH2; configured radius fix |
| MAPF-LNS2 | Jiaoyang-Li/MAPF-LNS2 | 1369823985a15944f9a339226d521f61605a6d17 | PP, adaptive LNS, initLNS=true, neighbor size min(16,N), full timed improvement (maxIterations=100000000) |
| ISS-MAPF-LNS | isomorphist/ISS-MAPF-LNS | b3359eb18e7ca91502ee156a841618f3043af15d | testML, 30 candidates, PP, adaptive LNS, neighbor size min(16,N), one learned selection + timed repair |

ISS is an available, learning-based LNS-family author implementation. It is
not a claim that Reviewer #2 meant this exact variant. The pretrained model
ships with that revision (directory random-32-32-20-k-050-ns-16-initsol-030-runs-041,
Git blob 9ed26a95b58a8a05a3e4a543cb0c11c8f49427b3). The fixed 64-feature
LambdaMART model is evaluated out-of-distribution on our maps; no retraining,
test-instance selection or model tuning. Training-feature semantics are retained
to match the shipped model, including upstream feature accumulation. Model
candidates use the pinned implementation's internal seeds 1..30; trial seed
controls subsequent randomized repair. A learned comparator is not a proof
of generalization or learning benefit. Report real prediction count, native
search iterations and success separately. Optional LNS-ML (hta1996/LNS-ML)
is not needed unless a reviewer explicitly requires it or ISS is inadequate.

### Source corrections

- ISS: fix success shadowing, row-major contiguous float buffer passed to
  LightGBM, check API results and prediction count, free booster, initialize
  timing fields, preserve all stages in a single inner steady-clock budget (including resets, validation and selected seed regeneration) plus outer wall budget, return on failed
  candidate generation, deterministic repair seed, portable Eigen/Boost/linking.
  The diagnostic ISS_ML_PREDICTION_OK is emitted only after successful prediction.
- CCBS: four collision-test / broadphase references to CN_AGENT_SIZE replaced
  by config.agent_size. The unmodified upstream default radius was inconsistent
  with the supplied geometry (observed 0.169 m penetration in a smoke case).
  This is explicitly a **radius-corrected pinned author implementation**, not
  an unmodified binary. Exact asynchronous action collision check precedes
  resampling; both must pass for geometry success.
- MAPF-LNS2: do not use maxIterations=0 (initialization only); permit actual
  iterative LNS under the time limit. Build-only Eigen include conventions fixed.
- Boost.System and MultiIndex header-only compatibility and CMake compatibility
  corrections are made by the installer. No replacement search algorithms.

## Fairness and domain separation

1. Continuous domain: reproducibly reconstructed v39 geometry, including
   actual circular Office obstacles; continuous sampled exact endpoints.
   CR-PR versus CCBS and continuous subset-repair. CCBS uses a collision-free
   graph with 0.61 m lattice backbone plus exact visible start/goal links.
   CCBS is continuous-time roadmap planning, not unrestricted continuous space.
2. Lattice domain: same geometry, exact shared lattice endpoints, never snap
   continuous cases. A vertex/swap-free unit four-neighbor schedule may pass
   a shared corner at different timestamps; minimum synchronized separation
   is h/sqrt(2), so h >= 2sqrt(2)r plus a positive guard, rounded upward to
   integer dt*vmax. Here h=0.85 m (85 samples). Search 16 offsets in quarter-cell
   increments (x then y = 0, 1/4, 1/2, 3/4); choose maximal largest connected
   component, ties first. No solver outcomes enter this map-only choice.
   Prune nodes and edges against exact circle/rectangle clearance. Sample
   unique starts and goals in that component. Narrow is highly saturated at
   N=100, so report coverage and interpret as stress, not equivalent continuous
   density. Never pool lattice and continuous metrics. The earlier 0.61 m
   lattice diagnostic stays historical, not formal evidence.
3. Time: common process start through validated output, including import,
   RRT initialization OR representation, model load and inference, native
   search, conversion and validation. Standardized frozen-case preparation
   before timing; one thread, sequential trials. Outer wall limit 5 s with
   0.25 s CR-PR cleanup grace (late solutions fail); native solver reserves
   0.50 s for output/validation and uses process-group cleanup. Record native
   subprocess time and internal CR-PR timing separately. Report measured
   successful-run latency and coverage/PAR2, not speed superiority due to
   compiled versus Python implementation. Native failure/timeout/adapter
   failure/malformed output remain in denominators.
4. Common output: physical geometry + endpoint success; strict additionally
   checks finite-difference velocity and acceleration. Report actual native
   success when returned, strict and geometric success separately, residual
   speed, acceleration, goal errors, SoC as geometric arc-length ratio,
   makespan in seconds, and failure reasons. Native integer number of steps
   and CCBS flowtime are retained, never compared as the same unit.
   Discrete and CCBS solvers do not impose the acceleration bound. A native
   success with kinematic violation is not a strict success. Do not
   time-scale only a baseline to manufacture compliance.

## Minimum-cost plan (formal experiments disabled until gate passes)

```bash
python -m scripts.revision_suite run --config config_v41.yaml --profile smoke --domain lattice --arms full --adapters experiments/adapters_native.json
python -m scripts.revision_suite run --config config_v41.yaml --profile smoke --domain continuous --arms full --adapters experiments/adapters_native.json --only CCBS
python -m scripts.revision_suite run --config config_v41.yaml --profile native_pilot --domain lattice --arms full --adapters experiments/adapters_native.json
python -m scripts.revision_suite run --config config_v41.yaml --profile native_pilot --domain continuous --arms full --adapters experiments/adapters_native.json --only CCBS
```

Smoke: two robots, no performance inference. Native pilot A (config_v41_pilot_a.yaml) 3 maps x N20/50/100
x one case x one seed = 9 per method; continuous/lattice tasks use disjoint
domain hashes. If smoke/representation failures recur, fix them. If the core
method fails to resolve realistic conflicts, stop formal evaluation and
diagnose (no selection of favorable cases, no use of v39 numbers as new results).
Candidate B uses the same cases at N20 in targeted_pilot and learned LNS N50 in learning_mid; it adds active target selection, best-pass repair and an equivalent faster validation. Only after a credible core-method gate, use 54 trials per stochastic arm
(3 maps x 3 sizes x 3 cases x 2 seeds), then freeze formal config.

| Formal group | Count | Rationale |
|---|---:|---|
| Full continuous CR-PR: 3 x 4 sizes x 20 independent cases x 5 seeds | 1200 | E1/E2 |
| Continuous CCBS: 3 x N50/100 x 20 x 1 | 120 | E4; reuse main CR-PR |
| Lattice CR-PR: 120 cases x 3 seeds | 360 | fair paired reference |
| CBSH2-RTC + EECBS: 120 cases x 1 x 2 | 240 | E3 |
| LaCAM + MAPF-LNS2 + ISS: 120 cases x 3 x 3 | 1080 | E3/E5 |
| Random-Matched, No-Repair, Subset-Repair: N50, 60 cases x 5 x 3 | 900 | E6/E7; Full reused |
| **Initial formal total, all methods** | **3900** | 5.42 h nominal 5 s upper budget, not elapsed wall time |

Three seeds for native/lattice initial coverage reduces the cost versus five
without reducing independent instances. Extend **only randomized methods**
to seeds 3 and 4 (240 extra per method using native_dense_extend) if inference
is unstable. If N50/100 is uniformly infeasible, report those results and
add the N20 matched stratum for a meaningful comparison. CCBS on lattice is
diagnostic/optional, since the required CCBS comparison is continuous.
Do not expand to new maps, hardware, N200/500, weak baselines, exhaustive
sensitivity or separate diversity-only ablation unless a supported claim needs it.
Do not claim independent diversity efficacy without a diversity ablation.

After author review and gate, commands (NOT executed in this revision):
```bash
# Add --allow-formal only after explicit scientific sign-off.
python -m scripts.revision_suite run --config config_v41.yaml --profile full --domain continuous --arms full --allow-formal
python -m scripts.revision_suite run --config config_v41.yaml --profile native_dense --domain continuous --arms none --adapters experiments/adapters_native.json --only CCBS --allow-formal
python -m scripts.revision_suite run --config config_v41.yaml --profile ablation --domain continuous --arms random_matched,no_repair,subset_repair --allow-formal
python -m scripts.revision_suite run --config config_v41.yaml --profile native_dense --domain lattice --arms full --adapters experiments/adapters_native.json --only CBSH2-RTC,EECBS,LaCAM,MAPF-LNS2,ISS-MAPF-LNS --allow-formal
```

Report by independent instance, not independent seed. Reuse the full-arm
rows for both comparisons and N50 ablations. Require exact paired case
hashes, check warm-start identity within CR-PR ablations by seed, counts
and completion, and compute between-instance uncertainty. Do not compare
success-conditioned path means without common-success coverage. Use
scripts.baselines.report on matching domain/density CSVs, retaining raw
rows/protocol, trajectories and failure logs. Missing native success is not
a negative observation; native status and returned-valid-output are distinct.
