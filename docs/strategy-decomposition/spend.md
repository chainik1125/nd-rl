# Spend (strategy-decomposition)

Running total: **$7.48** (console billing to 2026-11-30T00:00Z: seed 0 $2.92, seed 1 $1.76, seed 2 $2.80; all three pods self-terminated after a CUDA out-of-memory error in the panel readout; a resume is pending). Default compute: Runpod A40 secure pod at $0.59/h, one pod per paired seed (both arms sequentially, then the replay-only control), self-terminating at `ND_DEADLINE`. `code/strategy-decomposition/runpod/up.sh` appends the START line; the worker's own termination or `down.sh` (backstop) ends the session and `down.sh` appends the END line. Replace estimates with the console figure. Plan for the chain-recovery experiment (proposal, revised 2026-11-29): 36–45 A40-hours ≈ $21–27; the gate stage alone ≈ $1.50.

| date | pod | what | hours | cost | running total |
|---|---|---|---|---|---|
| 2026-11-29 | xchqwsn0064mtn | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-29T17:58:38Z on NVIDIA A40, ND_DEADLINE 2026-11-30T23:58:06Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | aeusrppdg5k1x7 | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-29T18:26:38Z on NVIDIA RTX A6000, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | 7oj13434m85s08 | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-29T18:27:00Z on NVIDIA A40, ND_DEADLINE 2026-12-01T00:26:18Z (est. 15 h), worker started 2026-11-29T20:00:23Z | | | |
| 2026-11-29 | all three | idle before launch while the Runpod Secret was corrected (seed 0 ≈ 2.0 h, seeds 1–2 ≈ 1.6 h) | ≈ 5.2 | (in the pod totals below) | |
| 2026-11-29 | xchqwsn0064mtn | seed 0 END 2026-11-29T22:48:50Z: self-terminated, exit 1, CUDA out of memory in the holdout round-2 panel readout (`--batch 2048`); console figure | 4.85 | $2.92 | $2.92 |
| 2026-11-29 | 7oj13434m85s08 | seed 1 END 2026-11-29T21:20:57Z: same failure in the holdout round-1 readout; console figure | 2.90 | $1.76 | $4.68 |
| 2026-11-29 | aeusrppdg5k1x7 | seed 2 END 2026-11-29T22:25:29Z: same failure in the holdout round-2 readout; console figure | 4.00 | $2.80 | $7.48 |
