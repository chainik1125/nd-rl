# Spend (strategy-decomposition)

Running total: **$7.48 billed** (console to 2026-11-30T00:00Z) **+ three A40 pods running since 2026-11-30T00:52Z** at $0.59/h each for the resume (expected ≈ 17–18 h each ≈ $31; session ≈ $38–39 against the proposal's $21–27, approved by Charles 2026-11-30 at the $30 estimate; the revision is noted in status.md). Default compute: Runpod A40 secure pod at $0.59/h, one pod per paired seed, self-terminating at `ND_DEADLINE`. `up.sh` appends the START line; the worker's own termination or `down.sh` (backstop) ends the session and `down.sh` appends the END line. Replace estimates with the console figure.

| date | pod | what | hours | cost | running total |
|---|---|---|---|---|---|
| 2026-11-29 | xchqwsn0064mtn | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-29T17:58:38Z on NVIDIA A40, ND_DEADLINE 2026-11-30T23:58:06Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | aeusrppdg5k1x7 | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-29T18:26:38Z on NVIDIA RTX A6000, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | 7oj13434m85s08 | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-29T18:27:00Z on NVIDIA A40, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | all three | idle before launch while the Runpod Secret was corrected (seed 0 ≈ 2.0 h, seeds 1–2 ≈ 1.6 h) | ≈ 5.2 | (in the pod totals below) | |
| 2026-11-29 | xchqwsn0064mtn | seed 0 END 2026-11-29T22:48:50Z: self-terminated, exit 1, CUDA out of memory in the holdout round-2 panel readout (`--batch 2048`); console figure | 4.85 | $2.92 | $2.92 |
| 2026-11-29 | 7oj13434m85s08 | seed 1 END 2026-11-29T21:20:57Z: same failure in the holdout round-1 readout; console figure | 2.90 | $1.76 | $4.68 |
| 2026-11-29 | aeusrppdg5k1x7 | seed 2 END 2026-11-29T22:25:29Z: same failure in the holdout round-2 readout; console figure | 4.00 | $2.80 | $7.48 |
| 2026-11-30 | 3z4uqfzko34gap | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-30T00:52:49Z on NVIDIA A40, ND_DEADLINE 2026-12-01T04:52:12Z (est. 14 h), worker not yet started | | | |
| 2026-11-30 | 23qw0h10c4016v | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-30T00:52:51Z on NVIDIA A40, ND_DEADLINE 2026-12-01T04:52:15Z (est. 14 h), worker not yet started | | | |
| 2026-11-30 | pozmqdqco61qd5 | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-30T00:52:53Z on NVIDIA A40, ND_DEADLINE 2026-12-01T04:52:09Z (est. 14 h), worker not yet started | | | |
