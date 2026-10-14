# elicit_frontier — results

Status: **run 2 complete** (80 of 80 points of the cut grid, proposal addendum of 2026-10-14; 2 ladder seeds × 2 mask
seeds for base and r8, random-init control on seed 0). By CLAUDE.md two ladder seeds are "signs of life", not a claim;
a third seed is the next run. Every number below is Lean-scored (`Lean (version 4.35.0, arm64-apple-darwin24.6.0,
commit eb6cafb7290e8bd5f29375 22d8d804f58f02bafc, Release)`, recorded in every `solve.json`). Independent recount: see
the last section.

Sources (all under `experiments/finetuning/elicit_frontier/`):
- `runs/points/<point>/` — run 2, one folder per point: `lr<lr>.json` (one per learning rate: losses, epochs, MDL),
  `best.json`, `sample.json`, `samples.jsonl` (8 proofs per test theorem), `solve.json` (Lean verdict counts per
  theorem), `train.log`, `sample.log`. Produced by the four shard kernels `cyulater123/nd-rl-elicit-frontier-s0..s3`
  (commit 8123309 code snapshot, T4×2, torch 2.11.0+cu128, fp16 training, fp32 evaluation; kernel logs and the
  `out.tar.gz` with the LoRA adapters stay in the gitignored `kaggle_output_shards/`).
- `runs/analysis.{json,md}` and `runs/analysis_{loss,solve}.png` — `code/finetuning/analyze_frontier.py` over the 80
  points: per-point table, frontiers, fits, intervals.
- `runs/baseline/` — the four untrained checkpoints sampled the same way on the laptop CPU (`run_baseline.sh`,
  `baseline_solve.json`), the solve_0 of GC_solve.
- `runs/points_run1/`, `runs/summary_run1.json`, `runs/solve_rates_run1.json` — run 1 (fp32, 4-lr grid, 15 points,
  quarantined for sampling OOM). Run 2 retrained every point; run-1 numbers are used only for the fp16 check.

## What ran

| | |
| --- | --- |
| points | 80 = 5 full fine-tunes (base s0/s1, r8 s0/s1, random init) + 72 (2 ckpts × 2 ladder seeds × 9 budgets × 2 mask seeds) + 3 random-init controls (k = 100, 3,000, 100,000; mask 0) |
| training runs | 160 (two learning rates per point: the run-1 best and its better neighbour; `RUN2_GRID` in the kernel) |
| budgets k | 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000 entries of the 270,336-entry rank-8 LoRA pool, plus full (9.56 M) |
| data | `data/s<seed>/stream_new_{train,val,test}.jsonl`, 256 / 128 / 128 proofs the base ladder of that seed never wrote (donor seed's proofs, Lean-accepted) |
| training | AdamW, constant lr, batch 8 proofs, patience 2 on validation loss, best-val restore, cap 60 epochs (no run 2 run hit it; all 80 bests stopped by patience, 4–53 epochs) |
| sampling | best run per point, 8 proofs × 128 test theorems at T 0.8, Dan's `env_generate` (gate off), batch 1,024 halved on OOM (used 1,024 / 512 / 256) |
| compute | 5.05 h wall on T4×2 (shards 1.06 + 1.31 + 1.35 + 1.33 h; Kaggle's meter charged 5.06 h), after run 1's 3.62 h and two sessions lost to a Kaggle dataset-mount failure (status.md). Sum of the 80 best training runs: 3.5 GPU-h. |
| fp16 check | the seven pre-registered run-1 pairs (base s0 k = 30, 10,000, 30,000, 100,000; base s0 / r8 s0 / r8 s1 full, each at its run-1 lr) agree with run 1's fp32 validation loss to ≤ 0.0001 nats with identical epoch counts (threshold 0.002). Of the 10 other shared runs, 9 agree within 0.0014; the random-init full fine-tune differs by 0.0215 nats (0.2472 → 0.2257, 28 → 32 epochs): a 30-epoch fit from random weights is not reproducible across precisions. Training was 1.6–2.0× faster. |

### Untrained checkpoints on the test stream (solve_0; `runs/baseline/`, CPU, 128 × 8, T 0.8)

| checkpoint | avg solve | pass@8 | completed /1,024 |
| --- | --- | --- | --- |
| base s0 | 0.007 | 0.05 | 412 |
| base s1 | 0.015 | 0.09 | 561 |
| r8 s0 | **0.854** | 0.96 | 934 |
| r8 s1 | **0.859** | 0.95 | 924 |

The stream is "new" for the base ladder only: **the r8 checkpoints already solve 85 % of these theorems before any
training**, more than after their own full fine-tune (0.76 / 0.71 below). So for r8 the frontier measures how fast a
loss gap closes on proofs r8 already writes in its own way, not the unlocking of a missing capability, and GC_solve is
undefined for r8 (its denominator is negative). The base baselines are not exactly zero (the stream filter used fewer
than 8 samples at T 0.8); they enter GC_solve as solve_0.

## Frontiers

Frontier value per (checkpoint, ladder seed, budget) = the mask seed with the lower **validation** loss (nothing is
chosen on test); the spread between the two mask seeds is next to it. GC_loss = (test0 − test_k) / (test0 − test_full)
on the 128 test proofs (nats per action token). Solve = mean over the 128 theorems of accepted/8 under Lean, with a
95 % bootstrap interval over theorems (2,000 resamples). GC_solve = (solve_k − solve_0) / (solve_full − solve_0).
"Emerged" = test theorems the untrained checkpoint solved 0/8 and this point solves ≥ 4/8 (CLAUDE.md's count).

### Base, ladder seed 0 (full fine-tune: test 0.0858 → 0.0496, solve 0.325 [0.27, 0.38], 41 emerged)

| k | GC_loss | mask spread | solve | 95 % CI | GC_solve | emerged |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.05 | 0.01 | 0.009 | [0.004, 0.015] | 0.01 | 0 |
| 30 | 0.09 | 0.01 | 0.007 | [0.001, 0.015] | 0.00 | 0 |
| 100 | 0.22 | 0.00 | 0.022 | [0.012, 0.034] | 0.05 | 0 |
| 300 | 0.42 | 0.03 | 0.039 | [0.021, 0.061] | 0.10 | 2 |
| 1,000 | 0.68 | 0.05 | 0.107 | [0.072, 0.148] | 0.32 | 10 |
| 3,000 | 0.81 | 0.03 | 0.160 | [0.119, 0.205] | 0.48 | 17 |
| 10,000 | 0.97 | 0.06 | 0.284 | [0.235, 0.336] | 0.87 | 34 |
| 30,000 | 1.00 | 0.04 | 0.361 | [0.302, 0.423] | 1.11 | 42 |
| 100,000 | 0.99 | 0.00 | 0.346 | [0.286, 0.407] | 1.06 | 47 |

Logistic fit in log k (9 points, leave-one-out range): **k50 = 442 (440–477)**, k90 = 5,500 (4,700–5,900) on loss;
k50 = 2,500 (2,100–3,000), k90 = 12,000 (9,700–14,000) on solve.

### Base, ladder seed 1 (full fine-tune: test 0.1013 → 0.0557, solve 0.372 [0.32, 0.43], 41 emerged)

| k | GC_loss | mask spread | solve | 95 % CI | GC_solve | emerged |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.02 | 0.00 | 0.007 | [0.002, 0.012] | −0.02 | 0 |
| 30 | 0.07 | 0.02 | 0.019 | [0.009, 0.029] | 0.01 | 0 |
| 100 | 0.17 | 0.00 | 0.024 | [0.012, 0.040] | 0.03 | 1 |
| 300 | 0.30 | 0.03 | 0.026 | [0.014, 0.041] | 0.03 | 0 |
| 1,000 | 0.59 | 0.05 | 0.071 | [0.049, 0.097] | 0.16 | 2 |
| 3,000 | 0.79 | 0.01 | 0.146 | [0.109, 0.184] | 0.37 | 10 |
| 10,000 | 0.91 | 0.01 | 0.234 | [0.186, 0.286] | 0.61 | 23 |
| 30,000 | 0.94 | 0.06 | 0.283 | [0.232, 0.340] | 0.75 | 28 |
| 100,000 | 1.00 | 0.03 | 0.336 | [0.279, 0.395] | 0.90 | 38 |

Fit: **k50 = 707 (660–713)**, k90 = 8,900 (8,000–9,400) on loss; k50 = 6,000 (5,400–6,400), k90 ≈ 180,000 (beyond
the grid) on solve.

### r8, ladder seed 0 (full fine-tune: test 0.0537 → 0.0423, solve 0.758 [0.70, 0.81]; untrained 0.854)

| k | GC_loss | mask spread | solve | 95 % CI |
| --- | --- | --- | --- | --- |
| 10 | 0.15 | 0.12 | 0.796 | [0.751, 0.838] |
| 30 | 0.14 | 0.08 | 0.787 | [0.742, 0.829] |
| 100 | 0.34 | 0.09 | 0.677 | [0.619, 0.732] |
| 300 | 0.52 | 0.03 | 0.685 | [0.633, 0.736] |
| 1,000 | 0.69 | 0.05 | 0.636 | [0.579, 0.693] |
| 3,000 | 0.96 | 0.03 | 0.685 | [0.631, 0.739] |
| 10,000 | 0.91 | 0.01 | 0.721 | [0.664, 0.775] |
| 30,000 | 1.03 | 0.03 | 0.746 | [0.689, 0.797] |
| 100,000 | 0.93 | 0.06 | 0.735 | [0.677, 0.789] |

Fit on loss: **k50 = 249 (233–277)**, k90 = 4,700 (3,500–6,800).

### r8, ladder seed 1 (full fine-tune: test 0.0634 → 0.0477, solve 0.706 [0.65, 0.76]; untrained 0.859)

| k | GC_loss | mask spread | solve | 95 % CI |
| --- | --- | --- | --- | --- |
| 10 | 0.06 | 0.03 | 0.821 | [0.772, 0.865] |
| 30 | 0.02 | 0.05 | 0.697 | [0.642, 0.749] |
| 100 | 0.28 | 0.06 | 0.651 | [0.597, 0.704] |
| 300 | 0.40 | 0.01 | 0.677 | [0.620, 0.733] |
| 1,000 | 0.60 | 0.02 | 0.658 | [0.598, 0.716] |
| 3,000 | 0.73 | 0.01 | 0.666 | [0.608, 0.722] |
| 10,000 | 0.84 | 0.06 | 0.711 | [0.654, 0.766] |
| 30,000 | 0.92 | 0.02 | 0.754 | [0.701, 0.806] |
| 100,000 | 0.92 | 0.00 | 0.723 | [0.667, 0.774] |

Fit on loss: **k50 = 556 (514–604)**, k90 ≈ 35,000 (30,000–81,000; the curve flattens at 0.92).

### Random init, seed 0 (full fine-tune: test 4.81 → 0.218 after 32 epochs, solve 0.001, 29 of 1,024 proofs complete)

| k | test | GC_loss vs own full | compression bits (epoch 1) | completed /1,024 | solve |
| --- | --- | --- | --- | --- | --- |
| 100 | 4.30 | 0.11 | 29,000 | 0 | 0.000 |
| 3,000 | 2.10 | 0.59 | 85,000 | 0 | 0.000 |
| 100,000 | 1.09 | 0.81 | 118,000 | 0 | 0.000 |
| full | 0.218 | 1.00 | 212,000 | 29 | 0.001 |

The control's loss frontier is **not** flat (the proposal expected GC_loss ≤ 0.1 up to 100,000): a randomly initialised
model's "full fine-tune" only reaches 0.22 nats, four times the base's starting loss, so closing most of *that* gap is
cheap, and learning the output format compresses hundreds of kilobits in the first epoch at every k. The control is
flat where it matters: no budget, including the full fine-tune, produces proofs (0 completed proofs below full, 0.001
solve at full), so nothing in the base frontier is explained by training the LoRA pool on this data from scratch.

![loss frontier](runs/analysis_loss.png) ![solve frontier](runs/analysis_solve.png)

## Against the pre-registered expectations (proposal "Expected numbers")

| expectation | seed 0 | seed 1 | verdict |
| --- | --- | --- | --- |
| base GC_loss ≤ 0.15 at k = 100 | 0.22 | 0.17 | above the prior in both seeds (small) |
| base GC_loss 0.4–0.7 at 1,000 | 0.68 | 0.59 | inside |
| base GC_loss ≥ 0.9 at 30,000 | 1.00 | 0.94 | inside |
| base k50 between 300 and 3,000 | 442 | 707 | inside |
| r8 k50 ≥ 3× smaller than base's | 249 vs 442 (1.8×) | 556 vs 707 (1.3×) | **left of the base in both seeds, but not by 3×** |
| r8 GC_loss at 100 ≥ 0.3 | 0.34 | 0.28 | borderline |
| random init GC_loss ≤ 0.1 for k ≤ 100,000 | 0.11 / 0.59 / 0.81 | – | **fails**: the normalisation against a 0.22-nat "ceiling" was the wrong control statistic; the solve-rate control (0 everywhere) holds |
| random init compression ≤ 0 up to 10,000 | +29k bits at k = 100 | – | fails for the same reason: format learning compresses from the first batch |
| GC_solve within 0.2 of GC_loss, base | 300: 0.42 vs 0.10; 1,000: 0.68 vs 0.32; 3,000: 0.81 vs 0.48; 10,000: 0.97 vs 0.87 | 1,000: 0.59 vs 0.16; 3,000: 0.79 vs 0.37; 10,000: 0.91 vs 0.61; 30,000: 0.94 vs 0.75 | **fails at 300–3,000 (seed 0) and 1,000–30,000 (seed 1)**: the loss frontier leads the solve frontier by ~0.75 decades (k50 442 vs 2,500; 707 vs 6,000) |
| "learning, not eliciting" divergence (GC_loss ≥ 0.5, GC_solve ≤ 0.2) | none | **k = 1,000 (0.59 vs 0.16)** | one budget, one seed |
| mask-seed spread of GC_loss ≤ 0.1 at k ≥ 1,000 | max 0.06 | max 0.06 | holds; at k ≤ 30 r8 s0 spreads 0.08–0.12 |
| wall clock ≤ 90 s per training run, 7–8 GPU-h | 58–575 s per run (fp16) | | prior 2–6× low; run 2 = 5.05 h T4×2 after the grid cut |

## What this says (two ladder seeds: signs of life)

1. **The base model's gap to its full fine-tune closes logistically in log k.** Half the loss gap closes with 440–710
   trainable entries out of 270,336 (0.2 % of the LoRA pool, 0.005–0.007 % of the 9.56 M weights), 90 % with 5,500–8,900.
   Both seeds, both mask seeds, within 0.06 of each other at every k ≥ 100. This is the plan's M1 number for the base:
   k50(base) ≈ 440 / 710.
2. **Sampled proofs lag the loss.** The solve frontier sits ~6× to the right of the loss frontier (k50 2,500 / 6,000)
   and its k90 is 12,000 / ~180,000. At k = 1,000 the base has closed 59–68 % of the loss gap but solves 7–11 % of the
   theorems (full fine-tune 33–37 %), and the emerged count is 2–10 of 128 against 41 for the full fine-tune. From
   k = 10,000 up the counts converge (23–47 emerged; 34 / 42 / 47 vs 41 on seed 0, 23 / 28 / 38 vs 41 on seed 1). Read
   with the paper: the first few hundred entries buy likelihood on the reference proofs; producing a complete,
   Lean-accepted derivation at T 0.8 needs an order of magnitude more.
3. **r8's loss frontier is left of the base's in both seeds (1.8× and 1.3× in k50), short of the pre-registered 3×, and
   the comparison is confounded:** r8 already solves 85 % of the test theorems untrained, and every fine-tune on the
   stream *lowers* its solve rate (full: 0.76 / 0.71; k ≤ 30: 0.79–0.82; k = 100–3,000: 0.64–0.69, intervals excluding
   0.85), while completed proofs drop from 934 to 875. Supervised fitting to another seed's proofs pulls an RL policy off
   its own proof style. r8's rows are a loss-fitting result, not an elicitation result; the plan's "does the number fall
   with RL" question needs a stream r8 does not already solve (questions.md).
4. **The random-init control rules out "the LoRA pool learns the data from scratch":** zero complete proofs at every
   budget and 0.001 solve after a full fine-tune, against 0.33–0.37 for the base. The loss-based control statistic
   written in the proposal was mis-specified and is replaced by the solve-based one.

## Raw samples read

42 theorem rows in total (26 in run 1 across base full, k = 3,000, k = 100, random-init full; 16 in run 2 across
r8 s0 k = 10, base s1 k = 10,000, random-init k = 100,000 and k = 100, r8 s1 k = 30, base s1 full, base s0 k = 10,000;
`runs/points/*/samples.jsonl` with the per-theorem accepted counts from `solve.json`). Accepted proofs are ordinary
natural-deduction derivations in ND line format; r8's accepted proofs are visibly padded (repeated `AS`/`NEGI`
sub-derivations and reiterations) where the base's are shorter; base failures are mostly a wrong rule inside a nested
box on long goals (`Or.elim on non-or`, `unbound`, `formula`); the random-init model's generations do not parse
(`action head`, `have name`, `formula`). Accepted counts per theorem range 0/8–8/8 within a point; nothing looked like a
scoring artefact.

## Selection effects and caveats

- Learning rate (two per budget) and mask seed are chosen on the validation split; test is never used for selection.
  With two learning rates every best sits on a "grid edge" by construction, so the proposal's edge rule is not
  informative for run 2; the run-2 grid was placed from run 1's bests one step past each run-1 edge.
- Run 2 replaced run 1 wholesale (same protocol, fp16); run-1 points are kept in `runs/points_run1/` and used only for
  the precision check.
- The untrained baselines were sampled on the laptop CPU, the trained points on T4s, with the same seed argument but
  different RNG streams; their intervals (±0.03–0.05) cover this. CPU loss evaluations differ from the T4 in the
  fourth decimal and are not mixed with Kaggle losses.
- Sampling batch size differed by point (1,024 / 512 / 256 after OOM halving): it changes which random draws each
  prompt gets, not the distribution.
- The random-init control has one seed and three budgets; the fp16/fp32 disagreement on its full fine-tune (0.02
  nats) widens the uncertainty on its GC_loss column, not on its solve column.
- Two ladder seeds, two mask seeds, 128 test theorems: intervals are over theorems; nothing here is a 3-seed claim.
  Nothing was dropped: 80 of 80 points trained and sampled, 160 of 160 training runs finite.

## Independent recount

Requested from a reviewer agent working from the raw per-point files only (no access to `analyze_frontier.py` or its
outputs): full fine-tune losses and solve rates, baseline solve rates, frontier GC_loss and solve with intervals at five
budgets per checkpoint, emerged counts, k50 refits, control numbers. Returned 2026-10-14 19:30 UTC: every GC_loss
(all 36 frontier values), every solve rate, every emerged count and all control numbers match the tables above to the
printed precision (one rounding difference: base s0 k = 30,000 GC_loss prints 0.99 in the recount, 1.00 here, value
0.995); bootstrap intervals agree within ±0.003 (different resampler); independent logistic refits give k50 = 444 / 688 /
251 / 552 against 442 / 707 / 249 / 556 here (≤ 3 % apart, different fitting grids); 80/80 points have all files, 0/80
stored solve rates disagree with their per-theorem counts, 0/80 best runs hit the epoch cap, test0 is identical across
all points of a checkpoint and equals the baseline file's test0. The reviewer also flagged, independently, that every
`edge` flag is true by construction of the two-value grid.
