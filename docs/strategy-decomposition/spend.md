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
| 2026-12-06 17:00:47Z | 4bpnrmacngjvw9 | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-06 17:03:05Z | 4bpnrmacngjvw9 | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.039 h; reconcile console billing | | | |
| 2026-12-06 17:14:06Z | o7n69ia76i2vn8 | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-06 17:23:52Z | o7n69ia76i2vn8 | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.163 h; reconcile console billing | | | |
| 2026-12-07 03:49:05Z | 4bp6ob1245aff1 | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:01:04Z | 4bp6ob1245aff1 | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.200 h; reconcile console billing | | | |
| 2026-12-07 04:01:16Z | mbgs9pwjl9k7m5 | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:11:37Z | mbgs9pwjl9k7m5 | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.173 h; reconcile console billing | | | |
| 2026-12-07 04:11:47Z | ixrbyti8imo1et | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:23:48Z | ixrbyti8imo1et | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.201 h; reconcile console billing | | | |
| 2026-12-07 04:23:56Z | 30uqjj2eqxji3g | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:35:39Z | 30uqjj2eqxji3g | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.196 h; reconcile console billing | | | |
| 2026-12-07 04:35:46Z | s7q74c0sprsjfu | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:44:57Z | s7q74c0sprsjfu | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.154 h; reconcile console billing | | | |
| 2026-12-07 04:45:08Z | pe22xv6qdbzezu | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 04:56:17Z | pe22xv6qdbzezu | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.186 h; reconcile console billing | | | |
| 2026-12-07 04:56:30Z | g65lajukmfru9q | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 05:06:57Z | g65lajukmfru9q | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.175 h; reconcile console billing | | | |
| 2026-12-07 05:07:11Z | 4o9rzz3e1s6n4g | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 05:17:06Z | 4o9rzz3e1s6n4g | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.166 h; reconcile console billing | | | |
| 2026-12-07 05:17:17Z | yphylm6q457sqg | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 05:28:45Z | yphylm6q457sqg | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.192 h; reconcile console billing | | | |
| 2026-12-07 05:28:51Z | 14qvz3otdtierb | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 05:40:05Z | 14qvz3otdtierb | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.188 h; reconcile console billing | | | |
| 2026-12-07 05:40:16Z | m5nmbpx1kwgcer | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 05:51:01Z | m5nmbpx1kwgcer | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.179 h; reconcile console billing | | | |
| 2026-12-07 05:51:10Z | 9ih5oedr23cndb | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:01:10Z | 9ih5oedr23cndb | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.167 h; reconcile console billing | | | |
| 2026-12-07 06:01:29Z | g8xefvpm57zimn | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:10:36Z | g8xefvpm57zimn | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.152 h; reconcile console billing | | | |
| 2026-12-07 06:10:47Z | 9l0ex196unptqx | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:19:21Z | 9l0ex196unptqx | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.143 h; reconcile console billing | | | |
| 2026-12-07 06:19:49Z | an7z8f23bcqoux | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:28:56Z | an7z8f23bcqoux | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.153 h; reconcile console billing | | | |
| 2026-12-07 06:29:05Z | g56n6t0dovv3uv | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:36:35Z | g56n6t0dovv3uv | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.125 h; reconcile console billing | | | |
| 2026-12-07 06:36:42Z | xniag202px8kgo | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:44:50Z | xniag202px8kgo | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.136 h; reconcile console billing | | | |
| 2026-12-07 06:44:58Z | wixzj24kpbf3ds | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 06:58:24Z | wixzj24kpbf3ds | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.224 h; reconcile console billing | | | |
| 2026-12-07 06:58:33Z | xp5uqhojrac5yq | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 07:11:31Z | xp5uqhojrac5yq | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.217 h; reconcile console billing | | | |
| 2026-12-07 07:11:46Z | hv76gn0a1p2qmm | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 07:24:35Z | hv76gn0a1p2qmm | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.214 h; reconcile console billing | | | |
| 2026-12-07 07:24:44Z | 72d1dewowepapu | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 07:35:05Z | 72d1dewowepapu | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.173 h; reconcile console billing | | | |
| 2026-12-07 07:35:12Z | 7urvmtpx7ctmxk | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 07:43:13Z | 7urvmtpx7ctmxk | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.134 h; reconcile console billing | | | |
| 2026-12-07 07:43:19Z | 46bontfoickhp8 | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 07:59:04Z | 46bontfoickhp8 | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.263 h; reconcile console billing | | | |
| 2026-12-07 07:59:15Z | zczo63o91ul50s | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 08:26:30Z | zczo63o91ul50s | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.455 h; reconcile console billing | | | |
| 2026-12-07 08:26:54Z | ba64kq9z5d4pox | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 09:20:44Z | ba64kq9z5d4pox | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.897 h; reconcile console billing | | | |

**2026-12-07 base-screen-1 total.** Across 27 single-A100 allocations, including the initial m03 attempt, the recorded creation-to-termination bounds sum to 5.664 pod-hours at $2.09/hour, or an estimated $11.84 for this campaign. Console billing reconciliation remains open. [Final screen](../../experiments/strategy-decomposition/base-strategy-screen/results.md)
| 2026-12-07 16:17:15Z | eu9ppu91qy645l | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 16:32:13Z | eu9ppu91qy645l | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.250 h; reconcile console billing | | | |
| 2026-12-07 16:32:21Z | xdbeyj7f4s937l | base-screen-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h | | | |
| 2026-12-07 16:53:34Z | xdbeyj7f4s937l | base-screen-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.09/h, pod rate $2.09/h, elapsed bound 0.354 h; reconcile console billing | | | |

**2026-12-07 exploratory m14 and m15 follow-up.** The two ended allocations used 0.604 A100 pod-hours at $2.09/hour, estimated $1.26. Including the original screen, the shared base-screen ledger now totals about 6.267 pod-hours and $13.10 estimated, pending billing reconciliation. [Follow-up results](../../experiments/strategy-decomposition/base-screen-m14-m15/results.md)
| 2026-12-08 16:10:08Z | oi3dllunqi9jgd | m14-reliability-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h | | | |
| 2026-12-08 17:32:06Z | oi3dllunqi9jgd | m14-reliability-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h, pod rate $2.09/h, elapsed bound 1.367 h; reconcile console billing | | | |
| 2026-12-09 05:38:31Z | q1cqgq7ow7agnr | three-step-recovery-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h | | | |
| 2026-12-09 05:47:29Z | q1cqgq7ow7agnr | three-step-recovery-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h, pod rate $2.09/h, elapsed bound 0.150 h; reconcile console billing | | | |
| 2026-12-09 14:51:27Z | kswpbseek9fbn8 | three-step-recovery-1 START, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h | | | |
| 2026-12-09 15:41:56Z | kswpbseek9fbn8 | three-step-recovery-1 END confirmed, NVIDIA A100 80GB PCIe, rate ceiling $2.50/h, pod rate $2.09/h, elapsed bound 0.842 h; reconcile console billing | | | |
