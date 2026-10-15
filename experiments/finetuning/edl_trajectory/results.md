# edl_trajectory — results (rerun of 2026-10-15; grid per the addendum: 2 seeds × {base, r2, r4, r8} × 3 orderings + controls)

Pre-registered in `proposal.md` (2026-10-12; addendum 2026-10-15 commit db3aa74, before the push). Two Kaggle shard kernels, one
ladder seed each (`kaggle_shards/s0`, `s1`; T4×2, two workers, torch 2.11.0+cu128, code snapshot nd-rl-code-8123309, Dan's fork
0c492902; every checkpoint and stream file md5-verified by the kernel): pushed 03:30Z and 03:35Z, DONE 03:39Z and 03:44Z, 14/14 runs
ok each, 0.13 h and 0.15 h of session time (≈ 0.29 h of quota; the meter read 9.52 h of 30 h afterwards). One run ≈ 60–70 s on a
T4 (control runs ≈ 35 s), so the 2026-10-14 session that showed RUNNING for 13 h was hung, not slow. Raw rows: `runs/<run>.jsonl`
(5 block rows + 1 final row each); kernel status and summary files `runs/kernel_*`; analysis `runs/analysis.{md,json,png}`
(`code/finetuning/analyze_edl.py`). 24 raw block/final rows read across six runs before this write-up; the block costs and
held-out losses behave as expected (the base's held-out loss on new_s1 falls 0.100 → 0.080 nats per token over the prefixes, r8's
stays ≈ 0.060). Reviewer recount (`runs/recount.md`, independent agent from the raw rows, first analysis read last): all 28 runs complete and
internally consistent (block sums equal the final totals exactly, checkpoints and streams match tags and seeds, both shards 14 ok /
0 failed and DONE); every EDL, prequential cost, L_test and block-0 value reproduced to printed precision; no discrepancies. Its
additional reads: against the proposal's per-round bands, r4 is outside 0.2–0.8 in both seeds (0.92, 3.50) and seed 1's r2 and r8
are outside theirs; past r2 the between-ordering SD (0.33–1.58) exceeds the ≤ 0.3 the proposal expected, which is the proposal's own
fallback case (report base vs r8 only; raise to 5 orderings or n = 256 before any round-by-round claim). The `seed` field in every
row is the torch training seed (0 throughout, as designed); the ladder seed enters through the checkpoint and stream files.

Definitions (proposal § Measures): EDL = Σ block nats − stream tokens × L_test, in bits per example of the 128-proof stream, where
L_test is the held-out loss of θ* (the checkpoint fine-tuned on all 128); "preq" = Σ block nats alone, in bits per example;
range = min–max over the three orderings of the training stream.

## Headline

RL's first rounds made the never-solved stream much cheaper to learn, and later rounds add nothing that EDL resolves at this
size. In both seeds every base ordering costs more than every r2 ordering: EDL falls from 5.4 / 5.9 bits per example (base) to
1.8 / 2.7 (r2). After r2 the two seeds disagree: seed 0 keeps falling (0.9 at r4, 0.1 at r8, with ranges of 2.2 and 2.3 bits
that overlap), seed 1 stays at 3.3–3.5 for r4 and r8. The prequential cost itself, without the L_test subtraction, falls
monotonically with round in both seeds (26.2 → 20.5 → 19.7 → 19.1 and 29.0 → 24.0 → 23.4 → 22.8 bits per example). The control
stream costs 0.3–1.6 bits per example with no consistent order (seed 0: r8 above base; seed 1: base above r8). Two seeds: signs
of life.

## seed 0, stream new

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 4.75, 5.90, 5.68 | 5.44 | 4.75–5.90 | 26.15 | 0.0557 | 38.0 | 0.492 |
| r2 | 1.13, 1.86, 2.30 | 1.76 | 1.13–2.30 | 20.47 | 0.0503 | 23.7 | 0.172 |
| r4 | 0.10, 0.36, 2.31 | 0.92 | 0.10–2.31 | 19.69 | 0.0505 | 20.6 | 0.050 |
| r8 | 0.63, 0.91, -1.34 | 0.07 | -1.34–0.91 | 19.11 | 0.0513 | 19.8 | 0.145 |

## seed 0, stream ctrl

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 0.33 | 0.33 | 0.33–0.33 | 13.79 | 0.0504 | 13.0 | nan |
| r8 | 0.77 | 0.77 | 0.77–0.77 | 13.08 | 0.0461 | 11.6 | nan |

## seed 1, stream new

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 6.05, 4.89, 6.84 | 5.93 | 4.89–6.84 | 29.04 | 0.0638 | 31.7 | 0.435 |
| r2 | 0.92, 3.73, 3.56 | 2.74 | 0.92–3.73 | 24.01 | 0.0587 | 20.0 | 0.486 |
| r4 | 3.13, 3.59, 3.78 | 3.50 | 3.13–3.78 | 23.43 | 0.0550 | 19.1 | 0.729 |
| r8 | 3.29, 2.61, 3.84 | 3.25 | 2.61–3.84 | 22.83 | 0.0540 | 18.3 | 0.979 |

## seed 1, stream ctrl

| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |
|---|---|---|---|---|---|---|---|
| base | 1.57 | 1.57 | 1.57–1.57 | 12.34 | 0.0418 | 10.8 | nan |
| r8 | 0.71 | 0.71 | 0.71–0.71 | 11.50 | 0.0419 | 11.0 | nan |

![edl](runs/analysis.png)

## Against the pre-registered numbers

| expectation | got | verdict |
|---|---|---|
| EDL on new_s monotone base > r2 > r4 > r8 in both seeds | seed 0 means 5.44 > 1.76 > 0.92 > 0.07; seed 1 means 5.93 > 2.74 < 3.50 > 3.25 | holds in seed 0 (means), fails in seed 1 after r2 |
| base > r2 robust to ordering | min base 4.75 / 4.89 > max r2 2.30 / 3.73 in both seeds | holds |
| between-ordering spread below the between-round steps | spread 1.2–2.8 bits at r2–r8 against steps of 0.2–0.9 bits after r2; the base → r2 step (3.2–3.7) exceeds every spread | holds for base → r2 only |
| seed-0 prior from `edl_mock` (same stream, ordering 0: 4.81 / 1.73 / 0.34 / 0.15) | 4.75 / 1.13 / 0.10 / 0.63 | reproduced to within 0.6 bits on a different device |
| ctrl_s ≤ 1.5 bits per example, no consistent order | 0.33 / 0.77 (seed 0), 1.57 / 0.71 (seed 1); order flips between seeds | holds except seed-1 base at 1.57, just above the bound |
| ratio EDL / (block-0 bits − L_test bits) falling with round | seed 0: 0.49, 0.17, 0.05, 0.15; seed 1: 0.44, 0.49, 0.73, 0.98 | falls in seed 0, rises in seed 1 |

By the proposal's "what we conclude": the mock's ordering was partly one draw. Rival reading (i) holds for r2 onward, where the
between-ordering spread is as large as the between-round differences, and rival reading (ii) holds for the shape after r2, since
seed 1 does not reproduce seed 0's fall to zero. What survives both seeds and all orderings is a single large step: from the base
to r2 the stream becomes 3–4 bits per example cheaper to learn, and the prequential cost keeps falling slowly afterwards. For the
plan's F3 plot this gives one robust EDL point per checkpoint family (base vs post-r2), not a four-point curve.

## Why EDL is noisy after r2 (reading the raw rows)

- EDL subtracts stream tokens × L_test, and L_test comes from one fine-tune of θ* on the same 128 proofs in the ordering's
  sequence. Between orderings of the same checkpoint L_test moves by up to 0.008 nats per token (seed 0 r8: 0.048–0.057), which
  is 32,000 tokens × 0.008 / ln 2 / 128 ≈ 2.9 bits per example, as large as the whole post-r2 range. The negative value for seed 0
  r8 ordering 2 (−1.34) is this: a θ* that generalised worse than the online learner.
- The prequential sum has no such subtraction and is the smoother read; it ranks the rounds the same way in both seeds. The paper's
  EDL is still the quantity we pre-registered, so both are reported.
- The denominator of the ratio measure (block-0 cost minus L_test) is small on the control stream, so that ratio is undefined there.

## Selection effects and caveats

- Streams: the new streams hold only theorems RL eventually reached (donor ladder solved by r8); they say nothing about theorems
  RL never reaches. Seeds 0 and 1 only; seed 2's streams are built and untouched. The EDL streams are not the frontier's files
  (same never-solved theorem sets, different split: 128 train + 128 held-out here).
- Recipe fixed (full arm, lr 3e-4, 2 passes, batch 8, as `edl_mock`); no tuning per checkpoint. One θ* per ordering.
- The pre-registered 87-run grid (3 seeds × 9 rounds) was cut to 28 by Charles's decision before the push (addendum); r1, r3,
  r5–r7 are unmeasured, so "after r2" means "at r4 and r8".
- Controls: one ordering each; seed-1 base at 1.57 bits per example is 0.07 above the pre-registered bound.
- No money spent; ≈ 0.29 h of Kaggle GPU quota.
