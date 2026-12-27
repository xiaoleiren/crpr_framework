# CR-PR Framework

A Python + NumPy/SciPy framework with a compiled FCL backend and native baseline adapters for **CR-PR (Collision Repair via Path Relinking)** for continuous multi-agent path planning in 2D environments.

This repository includes:

- independent single-agent RRT* initialization
- arc-length-based time alignment to a common discrete horizon
- diversity-preserving per-agent elite archives
- linear path relinking between elite trajectories
- kinematic repair operator `L_beta`
- swept collision checking with sparse broadphase filtering
- lexicographic objective `(Phi, SoC)`
- experiment aggregation utilities for instance-level and condition-level reporting
- benchmark scripts for reproducible runs and paper-style tables


## SWEVO V41 engineering revision

**Not submission-ready; formal experiment gate remains closed.** This revision
integrates pinned native CBSH2-RTC, EECBS, LaCAM, radius-corrected CCBS,
MAPF-LNS2 and learned ISS-MAPF-LNS, with real FCL and independent geometry,
endpoint and kinematic checks. The prior v39 numbers are historical, not
verified V41 results. Start with [V41 revision status](V41_REVISION.md),
[installation and protocol](NATIVE_BASELINES.md), and
[method/manuscript alignment](V41_METHOD_ALIGNMENT.md). Use
`config_v41.yaml` for the new diagnostic configuration; old configurations
and prior evidence are preserved. Formal runs require `--allow-formal`
after pilot review.

## V42–V49 research checkpoint (experimental, 2026-12-27)

The V41 `main.py` and benchmark entry points remain the default. The new
continuous reservation and joint/event/temporal search implementations are
opt-in research prototypes under `scripts/experimental/`; the physical
constraints and historical results are retained. V42 introduces conservative
time-block broadphase and optional swept repair in the shared geometry code.
The later research checkpoint is **not a submission-ready release**.

- [V42](V42_EXPERIMENTAL.md), [V43](V43_EXPERIMENTAL.md),
  [V44 dependency analysis](V44_DEPENDENCY_DIAGNOSTICS.md),
  [V44 capacity](V44_EXPERIMENTAL.md), [V46 integration](V46_INTEGRATED_RESEARCH.md)
- [V47](V47_EXPERIMENTAL_REPORT.md), [V48](V48_RESEARCH_REPORT.md),
  [V49](V49_RESEARCH_REPORT.md), [submission gate](SUBMISSION_GATE_V47.md)
- V49 mixed earliest/latest reservation repair: on six fresh Narrow N50
  instances, 3/6 strict successes vs 1/6 V47 and 0/6 archive without mixing.
  A V47-only success and all failures are retained. Dense-joint V49 regressed
  on a separate six-instance pilot (1/6 vs 2/6 V47). Narrow N80/N100 remain
  unsolved; all five successful mixed trajectories use the full motion cap.
  No causal novelty or overall superiority claim is made.

Quick reproduction (Linux, Python 3.12, C++17 compiler; one worker):

```bash
python -m pip install -r requirements-experimental.txt
bash scripts/experimental/build_kernels.sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V44_TERMINAL_PRUNE=0
python -m pytest -q tests scripts/experimental/v49/test_schedule.py
python scripts/experimental/v49/run_pair.py --out outputs/v49/repro_mixed \
  --modes v47,v49mixed,v49archive results/v49_checkpoint/frozen_mixed/*.npz
```

[Published compact evidence and frozen inputs](results/v49_checkpoint/README.md)
include all 52 recorded comparisons (including failures). The full checkpoint
archives retain raw logs, large trajectories and historical input/output paths;
these are not imported wholesale into Git. Reports preserve their original
checkpoint context and may refer to files present only in those archives.
Do not use the pilot numbers as formal benchmark results.

## V50 research branch (not main/default)

[Research report](V50_RESEARCH_REPORT.md) · [compact evidence and frozen fresh inputs](results/v50_checkpoint/README.md).
Budget-aware coverage: one new strict success in a six-instance fresh pilot
(1/6 vs 0/6 V47 and 0/6 V49 mixed), but N80/N100 remain unsolved.
All 173 regression tests pass. Offline quality diagnostics are separate
from the original 5 s feasibility budget. No default solver is replaced.

## Repository Structure

```
cr-pr/
├─ README.md
├─ pyproject.toml
├─ requirements.txt
├─ config.yaml
├─ main.py
├─ scripts/
│  ├─ run_benchmark.py
│  └─ make_tables.py
├─ src/
│  ├─ __init__.py
│  ├─ collision.py
│  ├─ config.py
│  ├─ cr_pr.py
│  ├─ elite_manager.py
│  ├─ environment.py
│  ├─ experiment_stats.py
│  ├─ geometry.py
│  ├─ kinematic.py
│  ├─ metrics.py
│  ├─ objective.py
│  ├─ repair_operator.py
│  └─ rrt_star.py
├─ tests/
│  ├─ conftest.py
│  ├─ test_collision.py
│  ├─ test_crpr_integration.py
│  ├─ test_crpr_metadata.py
│  ├─ test_crpr_smoke.py
│  ├─ test_environment.py
│  ├─ test_experiment_stats.py
│  ├─ test_geometry.py
│  ├─ test_kinematic.py
│  ├─ test_metrics.py
│  ├─ test_objective.py
│  ├─ test_repair_operator.py
│  └─ test_rrt_star.py
└─ results/
```

## Core Features

### Planning pipeline

- independent RRT* planning for each agent
- path resampling / time alignment to a common time horizon
- elite archive construction for each agent
- pair selection from elite archives
- linear relinking over `alpha in {0, Δα, ..., 1}`
- collision repair using `L_beta`
- acceptance under lexicographic score improvement

### Feasibility and safety

- obstacle and boundary feasibility checks
- swept segment-segment collision checking between agents
- swept segment-rectangle checking for obstacles
- kinematic feasibility under velocity and acceleration bounds
- relinking-segment clearance screening heuristic

### Evaluation and reporting

- run-level solver outputs with experiment metadata
- instance-level aggregation over seeds
- condition-level aggregation over instances
- capped runtime summaries
- success-only aggregation for `soc_ratio`, `makespan`, and `phi`
- paired-test and bootstrap utilities in `src/metrics.py`

## Installation

Install dependencies:

```
pip install -r requirements.txt
```

## Optional editable install:
```
pip install -e .
```

## Quick Start

Run the full test suite:
```

pytest tests -q
```

Run a simple solver entrypoint:
```
python main.py --env Narrow --n_agents 20 --seeds 5
```

Running Benchmarks

Use the benchmark script to generate raw run-level outputs and aggregated statistics.

Example:
```
python scripts/run_benchmark.py \
  --envs Narrow,Office,Warehouse \
  --n-agents 4,8,16 \
  --instances 10 \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --output-dir outputs/benchmark \
  --stem crpr
```
## This script saves:

raw run-level CSV

prepared run-level CSV with capped runtimes

instance-level summary CSV

condition-level summary CSV

summary JSON

manifest JSON

# Building Paper-Style Tables

Generate paper-ready tables from a raw or prepared runs CSV:
```
python scripts/make_tables.py \
  --input-csv outputs/benchmark/crpr_raw_runs.csv \
  --output-dir outputs/tables \
  --stem crpr
```
# This script saves:

prepared runs CSV

instance summary CSV

condition summary CSV

paper-style CSV table

paper-style Markdown table

## Output Fields

A typical CRPR.run() result dictionary includes:

method

env_name

instance_id

success

t_init_ms

t_res_ms

t_e2e_ms

phi

soc

soc_ratio

makespan

n_agents

seed

accepted_candidates

candidate_count

mean_repair_passes

outer_iterations

These fields are directly consumed by src/experiment_stats.py.

## Aggregation Logic

src/experiment_stats.py performs three levels of processing:

run-level normalization

instance-level aggregation over seeds

condition-level aggregation over instances

Default grouping:

instance-level: (method, env_name, n_agents, instance_id)

condition-level: (method, env_name, n_agents)

Runtime statistics are capped by timeout_ms.

Metrics such as soc_ratio, makespan, and phi are aggregated over successful runs only.

## Supported Environments

Currently included environments:

Narrow

Office

Warehouse

These are defined in src/environment.py.

## Important Note

This repository keeps the implementation in pure Python + NumPy/SciPy.

The swept collision oracle is therefore a geometric approximation rather than a literal FCL-backed implementation. If exact parity with an FCL-based checker is required, src/collision.py can be replaced with a python-fcl backed implementation while preserving the same public interface.

Likewise, the current implementation follows the paper-style CR-PR workflow closely, while some engineering choices remain approximation-oriented for portability and reproducibility.

## Reproducibility Notes

start/goal sampling is seed-controlled

solver outputs include seed, env_name, and instance_id

benchmark runs save a manifest JSON with configuration and run ranges

outputs are stored in CSV/JSON format for downstream analysis

## Recommended Workflow

run pytest to validate the repository

run scripts/run_benchmark.py for experiment generation

inspect raw and prepared run-level CSVs

run scripts/make_tables.py to build summary tables

export the resulting CSV / Markdown tables into reports or papers

### Result files produced by `main.py`

A typical run such as:

```
python main.py --env Narrow --n_agents 2 --seeds 5 --instances 1 --output results
```
produces files like:

Narrow_N2_raw_runs.csv: raw run-level outputs from CRPR.run()

Narrow_N2_legacy_runs.csv: backward-compatible single-table summary input

Narrow_N2_legacy_summary.json: backward-compatible aggregate summary

Narrow_N2_runs.csv: normalized run-level table with capped runtimes

Narrow_N2_instance_summary.csv: aggregation over seeds for each instance

Narrow_N2_condition_summary.csv: aggregation over instances for each condition

Narrow_N2_experiment_summary.json: experiment-level summary metadata

Narrow_N2_manifest.json: run manifest with configuration and output paths

## Using `config.yaml` and `main.py`

The file `config.yaml` stores the default solver hyperparameters used to build `CRPRConfig`.

Run a single experiment batch with:

```
python main.py --env Narrow --n_agents 20 --seeds 5 --instances 1 --config config.yaml --output results
```

Arguments:

--env: one of Narrow, Office, Warehouse

--n_agents: number of agents

--seeds: number of seeds per instance

--instances: number of instances to run

--config: path to YAML config file

--output: directory for saving results

This command saves:

raw run-level CSV

legacy summary CSV / JSON

prepared run-level CSV

instance-level summary CSV

condition-level summary CSV

manifest JSON




## SWEVO revision audit (experimental code, not the March artifact)

See [SWEVO_REVISION.md](SWEVO_REVISION.md). The signed-clearance/synchronized-disc
revision changes algorithm behaviour, and does **not** reproduce historical
FCL-based tables. Treat the original results as unverified until original logs
and executable are recovered. Run the test and pilot commands before scaling.

## SWEVO revision experiment workflow

See [SWEVO_REVISION.md](SWEVO_REVISION.md) for the staged experiment design, limitations, frozen instances and resumable runner. See [TEST_REPORT.md](TEST_REPORT.md) for verified checks.

## Native FCL backend and v39 reconstruction

An optional compiled `python-fcl==0.7.0.8` swept-volume backend is now available.
It uses synchronized relative-motion capsules and true circular Office
obstacles in the separately named v39-reconstruction map profile. The default
analytic configuration and historical results are unchanged.

```bash
python -m pip install -r requirements-fcl.txt
python -m scripts.fcl_reproduction run --profile smoke --save-trajectories
python -m scripts.fcl_reproduction run --profile pilot
```

See [FCL_REPRODUCTION.md](FCL_REPRODUCTION.md) for the primitive semantics,
v39 differences, reproducibility protocol and pilot gate. The original v39
binary and raw experiment logs have not been recovered.

**Observed pilot (2026-12-27):** [initial paired reconstruction](results/fcl_reconstruction_initial/REPORT.md)
and [matched engineering follow-up](results/fcl_reconstruction_followup/REPORT.md).
The original v39 success rates were not reproduced. The opt-in
`config_fcl_followup.yaml` improves initialization and enables incumbent repair
after a rejected relinking screen; it is a separate algorithm variant, not a
replacement for the published experiment. Do not launch the formal sweep until
the pilot gate is satisfied.

