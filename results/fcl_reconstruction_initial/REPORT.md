# Initial reconstruction: actual smoke and paired pilot, 2026-12-27

**Pilot gate: FAIL.** This is a newly generated diagnostic corpus, not the v39
raw data; the original binary, coordinates, RNG streams and baseline logs were
not recovered. Do not replace the paper's tables with these tiny samples.

* Native library: python-fcl 0.7.0.8 wheel, linked libfcl.so.0.7.0 (verified
  with ldd). Python 3.12, single-thread environment; hardware and exact source
  fingerprints in the protocol JSON.
* Smoke: one reconstructed Narrow N=2 case, seed 0. Analytic and FCL both
  geometrically/endpoint feasible, same warm-start SHA256 and SoC ratio
  1.0518799122. Neither was strictly kinematically feasible. FCL made 13 actual
  narrow-phase queries, 0 boundary resolutions. E2E 146.32 ms (analytic) and
  43.41 ms (FCL) in this single observation, not an estimate of speedup.
* Pilot: 3 environments x 4 sizes (20/50/80/100) x 1 fixed instance x 2 seeds
  x 2 backends = 48 actual trials. All 24 analytic trials timed out. FCL:
  23 timeouts, 1 RRT initialization failure ( Warehouse N80 seed 1);
  0 successes for each backend. Therefore successful-run runtime/SoC means
  are undefined. No extrapolation to the published v39 success rates.
* Warm start completed and hashed on 3/24 analytic trials, 8/24 FCL trials;
  all 3 directly comparable paired warm-start hashes agree. The observed
  candidate-event/count fields total zero; a deadline raised during a candidate
  may occur before the event is logged, so zero does not prove no candidate
  had been entered in every aborted trial. No accepted candidate was recorded.
* Among FCL rows with completed solver initialization and instrumented counts,
  14,651 actual narrow-phase calls took 1,075.35 ms total instrumented query
  time (0.0734 ms/call), no boundary resolutions or explicit oracle
  disagreements. Initialization-aborted rows have no counts; this is not
  all query work and is not the original workstation's primitive benchmark.
* The measured wall-clock durations of some unsuccessful runs overshoot the
  5 s deadline (up to 6,948.51 ms) due to coarse-grained NumPy/validation
  work; these runs remain failures, not truncated successful observations.
* The historical v39 reference cells are transcribed in pilot_comparison.csv
  and are kept separate from the observed columns. The v39 success rates
  span 85–99.8%; this pilot observed 0/2 for every environment/size/backend
  cell. The corpus, algorithms, hardware, and sample sizes differ.

## Evidence

- pilot_protocol.json: exact configuration, source hash, platform,
  seed assignments and frozen instance hashes.
- pilot_raw_runs.csv: all 48 observed trial rows, including timeouts.
- pilot_comparison.csv: per-cell results and clearly labelled v39 references.
- smoke_protocol.json, smoke_raw_runs.csv, smoke_comparison.csv:
  standalone paired smoke run. The local trajectory-file path was removed
  from exported smoke CSV; metric values retained. Recreate artifacts with
  `--save-trajectories`.

No original v39 results, manuscript figures or historical repository result
files have been overwritten.
