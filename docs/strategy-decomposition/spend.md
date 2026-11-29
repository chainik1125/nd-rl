# Spend (strategy-decomposition)

Running total: **≈ $3.2 idle before launch** (console figure pending; three pods billing $0.59 + $0.59 + $0.69 per hour since 17:58/18:26 UTC 2026-11-29, workers started 2026-11-29T20:00:23Z). Default compute: Runpod A40 secure pod at $0.59/h, one pod per paired seed (both arms sequentially, then the replay-only control), self-terminating at `ND_DEADLINE`. `code/strategy-decomposition/runpod/up.sh` appends the START line; the worker's own termination or `down.sh` (backstop) ends the session and `down.sh` appends the END line. Replace estimates with the console figure. Plan for the chain-recovery experiment: 51–62 A40-hours ≈ $30–37 (log 2026-11-28); the gate stage alone ≈ $1.50.

| date | pod | what | hours | cost | running total |
|---|---|---|---|---|---|
| 2026-11-29 | xchqwsn0064mtn | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-29T17:58:38Z on NVIDIA A40, ND_DEADLINE 2026-11-30T23:58:06Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | aeusrppdg5k1x7 | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-29T18:26:38Z on NVIDIA RTX A6000, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | 7oj13434m85s08 | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-29T18:27:00Z on NVIDIA A40, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | all three | idle before launch while the Runpod Secret was corrected (seed 0 ≈ 2.0 h, seeds 1–2 ≈ 1.6 h) | ≈ 5.2 | ≈ $3.2 | ≈ $3.2 |
