# V49 compact evidence

`comparisons.csv` is a lossless-for-listed-fields extraction of all 52 rows
from the five historical V49 external-run JSONL files (including failures).
The raw checkpoint contains additional diagnostics, trajectories and exact
commands. No historical run was relabeled; blank values were unavailable or
not applicable. Timing reflects the original machine, not a fresh benchmark.

Frozen input NPZ files are byte-for-byte copies, with instance hashes retained.
`frozen_v48` is the development batch, `frozen_inputs` is the first V49 dense
pilot (subsequently inspected), and `frozen_mixed` the second frozen pilot.
Every case uses one algorithm seed; only the second batch was fresh for the
mixed-direction comparison. See the V49 report for limitations.
