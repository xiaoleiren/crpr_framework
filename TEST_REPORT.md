# Verification report — 2026-12-27

> Historical revision note. For the latest V41 integration, see [V41_REVISION.md](V41_REVISION.md), [NATIVE_BASELINES.md](NATIVE_BASELINES.md) and the V41 diagnostic results. Prior counts and limitations below describe earlier versions.

Base remote: xiaoleiren/crpr_framework main d1fbe3e68ef9bbd0906db1212ca9b80aaec09d1c.

- Python 3.12, installed requirements, pytest 9.2.0.
- `python -m pytest -q`: **75 passed**, 13 dependency deprecation warnings, no failures.
- Frozen corpus test checks identity, corruption, timeout, external output,
  trajectory retention, deterministic resume; prioritized wait resolves a toy crossing.
- Actual smoke: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.revision_suite run --profile smoke --arms full --adapters experiments/adapters_local.json --root /tmp/crpr_swevo_smoke2`.
  Both methods finished on the same Narrow N=2 frozen case, with geometry and
  endpoints accepted but strict kinematic feasibility false. This is not paper data.
- Original submitted implementation is not established: repository uses NumPy,
  not the manuscript's compiled FCL. There is no verified external SOTA solver
  integration and no new formal large-N results. Stop at the pilot gate until
  these are resolved. See SWEVO_REVISION.md.
