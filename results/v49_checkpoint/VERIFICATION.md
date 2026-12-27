# Integration verification — 2026-12-27

- Compared all pre-existing files against GitHub main `359b47eda37b528c10c1c722032a2a1c7b430065`; five shared source files differ, no historical result file differs. No deletions.
- Original V49 SHA256 manifest verified before the integration changes; compiled binaries are not committed.
- All 18 experimental native kernels rebuilt from C++17 sources.
- `python -m pytest -q tests scripts/experimental/v49/test_schedule.py`: **169 passed**, 13 deprecation warnings, 54.58 s on integration host.
- Python 3.12; numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, python-fcl 0.7.0.8, OR-Tools 9.15.6755, pytest 9.2.0.
- 52 original raw comparison records independently aggregated: fixed dense 3/5 vs 2/5; fresh dense 1/6 vs 2/6; fixed mixed 2/4 vs 0/4; fresh mixed 3/6 vs 1/6 V47 and 0/6 no-mix; lean mixed-only 1/4 selected cases.
- The original V41 entry points remain unchanged; shared V42 conservative screening is included, and optional swept repair is not enabled by default. This checkpoint does not establish formal superiority or submission readiness.
