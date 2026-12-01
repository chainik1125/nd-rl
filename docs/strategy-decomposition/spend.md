# Spend (strategy-decomposition)

Running total: **$61.53 billed** (console, all 15 pods of session `cr-k12drop-1`, complete 2026-11-30T09:18Z: first run $7.48, A40 resume $2.23, unused A40s $0.21, replay-only A100 pods $10.42, holdout A100 pods $41.20; 40.3 pod-hours against the proposal's $21–27). Later sessions add their own lines below. `up.sh` appends the START line; the worker's own termination or `down.sh` (backstop) ends the session and `down.sh` appends the END line. Replace estimates with the console figure.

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
| 2026-11-30 | ivsnko11mtpq6s | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-30T02:18:26Z on NVIDIA A40, ND_DEADLINE 2026-12-01T22:18:16Z (est. 22 h), worker not yet started | | | |
| 2026-11-30 | 37ps1x6mskd56h | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-30T02:18:46Z on NVIDIA A40, ND_DEADLINE 2026-12-01T22:18:10Z (est. 22 h), worker not yet started | | | |
| 2026-11-30 | fw1xayn8bkttor | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-30T02:18:50Z on NVIDIA A40, ND_DEADLINE 2026-12-01T22:18:13Z (est. 22 h), worker not yet started | | | |
| 2026-11-30 | rn22mxf87g125e | chain-recovery session cr-k12drop-1 seed 1 START 2026-11-30T02:23:57Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T14:23:44Z (est. 18 h), worker not yet started | | | |
| 2026-11-30 | 4u2uykwp9h3318 | chain-recovery session cr-k12drop-1 seed 0 START 2026-11-30T02:24:11Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T14:23:40Z (est. 18 h), worker not yet started | | | |
| 2026-11-30 | 2qq23bkxrkf1x0 | chain-recovery session cr-k12drop-1 seed 2 START 2026-11-30T02:24:17Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T14:23:47Z (est. 18 h), worker not yet started | | | |
| 2026-11-30 | 37ps1x6mskd56h | END 2026-11-30T02:25:03Z (<= 0.1 h at $0.59/h; replace with the console figure) | 0.1 | $0.07 (console) | |
| 2026-11-30 | fw1xayn8bkttor | END 2026-11-30T02:25:05Z (<= 0.1 h at $0.59/h; replace with the console figure) | 0.1 | $0.07 (console) | |
| 2026-11-30 | ivsnko11mtpq6s | END 2026-11-30T02:25:06Z (<= 0.11 h at $0.59/h; replace with the console figure) | 0.11 | $0.07 (console) | |
| 2026-11-30 | p4qxorsgke2j7d | chain-recovery session cr-k12drop-1 seed 1-replay START 2026-11-30T02:54:23Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T00:54:09Z (est. 11 h), worker not yet started | | | |
| 2026-11-30 | tnrc5owqhxrtf6 | chain-recovery session cr-k12drop-1 seed 0-replay START 2026-11-30T02:54:41Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T00:54:06Z (est. 11 h), worker not yet started | | | |
| 2026-11-30 | x5jgawufqheyst | chain-recovery session cr-k12drop-1 seed 2-replay START 2026-11-30T02:54:48Z on NVIDIA A100 80GB PCIe, ND_DEADLINE 2026-12-01T00:54:12Z (est. 11 h), worker not yet started | | | |
| 2026-11-30 | tnrc5owqhxrtf6 | replay-only pod END 2026-11-30T04:27:19Z: completed (exit 0, all 8 replay rounds + readouts); console figure (final, read 16:00Z; the $2.40 read at 05:00Z was partial) | 1.55 | $3.27 | |
| 2026-11-30 | p4qxorsgke2j7d | replay-only pod END 2026-11-30T04:44:07Z: completed (exit 0, all 8 replay rounds + readouts); console figure (final, read 16:00Z; the $2.40 read at 05:00Z was partial) | 1.83 | $3.86 | |
| 2026-11-30 | x5jgawufqheyst | replay-only pod END 2026-11-30T04:28:06Z: completed (exit 0, all 8 replay rounds + readouts); console figure (final, read 16:00Z; the $2.40 read at 05:00Z was partial) | 1.57 | $3.29 | |
| 2026-11-30 | pozmqdqco61qd5 | seed 0 A40 resume END 2026-11-30T01:42:58Z: self-terminated after CUDA OOM in the ladder sampler (round 3); console figure | 0.85 | $0.51 | |
| 2026-11-30 | 3z4uqfzko34gap | seed 1 A40 resume END 2026-11-30T02:17:48Z: stopped for the batch fix, finisher uploaded; console figure | 1.42 | $0.86 | |
| 2026-11-30 | 23qw0h10c4016v | seed 2 A40 resume END 2026-11-30T02:17:50Z: stopped for the batch fix, finisher uploaded; console figure | 1.42 | $0.86 | |
| 2026-11-30 | 2qq23bkxrkf1x0 | seed 2 holdout A100 END 2026-11-30T08:21:47Z: completed (exit 0; holdout ladder rounds 3–8 with readouts, eight control readouts, final sync), self-terminated; console figure | 5.96 | $12.55 | $32.89 |
| 2026-11-30 | rn22mxf87g125e | seed 1 holdout A100 END 2026-11-30T09:06:58Z: completed (exit 0; holdout ladder rounds 3–8 with readouts, eight control readouts, final sync), self-terminated; console figure | 6.72 | $14.13 | $47.02 |
| 2026-11-30 | 4u2uykwp9h3318 | seed 0 holdout A100 END 2026-11-30T09:17:58Z: completed (exit 0; holdout ladder rounds 3–8 with readouts, eight control readouts, final sync), self-terminated; console figure | 6.90 | $14.52 | $61.53 (console sum of the 15 pods; row sums differ by a cent of rounding) |
| 2026-11-30 16:07:01Z | r1y2bjt9ghblg5 | cc-r5-1 START, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h | | | |
| 2026-11-30 16:17:12Z | r1y2bjt9ghblg5 | cc-r5-1 END confirmed, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h, pod rate $2.19/h, elapsed bound 0.170 h; reconcile console billing | | | |
| 2026-11-30 16:18:06Z | isczub99uxcz8v | cc-r5-1 START, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h | | | |
| 2026-11-30 16:21:20Z | isczub99uxcz8v | cc-r5-1 END confirmed, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h, elapsed bound 0.054 h; reconcile console billing | | | |
| 2026-11-30 16:21:37Z | cvlh3c4247ara3 | cc-r5-1 START, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h | | | |
| 2026-11-30 16:28:33Z | cvlh3c4247ara3 | cc-r5-1 END confirmed, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h, pod rate $2.19/h, elapsed bound 0.116 h; reconcile console billing | | | |
| 2026-12-01 05:50:32Z | c43wrcext0ncq9 | cc-r5-anyorder-1 START, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h | | | |
| 2026-12-01 05:57:56Z | c43wrcext0ncq9 | cc-r5-anyorder-1 END confirmed, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h, pod rate $2.19/h, elapsed bound 0.124 h; reconcile console billing | | | |
| 2026-12-01 06:00:16Z | oyx2ieig1aznpi | cc-r5-anyorder-1 START, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h | | | |
| 2026-12-01 06:15:39Z | oyx2ieig1aznpi | cc-r5-anyorder-1 END confirmed, NVIDIA A100-SXM4-80GB, rate ceiling $2.50/h, pod rate $2.19/h, elapsed bound 0.257 h; reconcile console billing | | | |
