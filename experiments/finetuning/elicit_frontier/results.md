# elicit_frontier — results

Status: **interim, run 1 only** (15 of 95 pre-registered points; one ladder seed, one mask seed for every number
below). Nothing here is a comparison or a claim; by CLAUDE.md one seed is signs of life. Run 2 (resume, cut grid,
proposal addendum of 2026-10-14) is what the conclusions will rest on. Numbers were not recounted independently yet.

Sources: `runs/summary_run1.json` (the kernel's per-point summary, kernel version 2, T4×2, torch 2.11.0+cu128),
`runs/points/<point>/` (training curves `lr*.json`, `best.json`, `sample.json`, `samples.jsonl`, `solve.json`),
`runs/solve_rates_run1.json` (local Lean judge, `Lean (version 4.35.0, ...)` recorded in the file; 128 test theorems ×
8 samples per point), `runs/kernel_run1.log` (the kernel log; `kaggle_output/` itself is gitignored).

## What ran

Points attempted in order: the five full fine-tunes (base s0/s1, r8 s0/s1, random init s0), then base s0 mask 0 at the
nine budgets, then r8 s0 k = 10. Training finished for all 15 points (4 lrs each, 60 training runs). Sampling at
batch 1024 ran out of GPU memory on 8 of them (`sample.log`: `torch.OutOfMemoryError`, 15 GB T4), which the kernel
counted as failed points; three in a row tripped the stop rule at 3.62 h. So loss numbers exist for 15 points and
Lean solve rates for 7.

## Base, ladder seed 0, mask seed 0 (n = 128 test theorems, 1 seed)

Loss is nats per action token on the test split; gap closure GC_loss = (test0 − test_k) / (test0 − test_full) with the
full fine-tune of the same checkpoint (test 0.0858 → 0.0496). Solve = mean over theorems of accepted/8 under Lean;
GC_solve = solve_k / solve_full; the base itself solves none of these theorems by construction of the stream.

| k | best lr (edge?) | epochs | test loss | GC_loss | compression bits (epoch 1) | completed /1024 | solve | pass@8 | GC_solve |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1.0 (edge) | 10 | 0.0841 | 0.05 | 85 | 406 | 0.006 | 0.05 | 0.02 |
| 30 | 1.0 (edge) | 8 | 0.0836 | 0.06 | 124 | OOM | – | – | – |
| 100 | 0.3 | 15 | 0.0778 | 0.22 | 224 | 361 | 0.031 | 0.12 | 0.10 |
| 300 | 0.1 | 20 | 0.0707 | 0.42 | 246 | 393 | 0.039 | 0.18 | 0.12 |
| 1,000 | 0.01 (edge, low) | 53 | 0.0611 | 0.68 | 104 | 495 | 0.113 | 0.29 | 0.36 |
| 3,000 | 0.1 | 10 | 0.0570 | 0.79 | 1,729 | 493 | 0.182 | 0.49 | 0.58 |
| 10,000 | 0.03 (edge, high) | 6 | 0.0507 | 0.97 | 1,914 | OOM | – | – | – |
| 30,000 | 0.01 | 6 | 0.0498 | 1.00 | 1,937 | OOM | – | – | – |
| 100,000 | 0.003 | 6 | 0.0501 | 0.99 | 1,912 | OOM | – | – | – |
| full (9.56 M) | 1e-4 (edge, low) | 4 | 0.0496 | 1.00 | 2,669 | 619 | 0.313 | 0.68 | 1.00 |

"completed" is the number of the 1,024 generations that reached a complete proof in Dan's environment (the rest end as
`LEANPARSE env: ...`); only completed proofs go to Lean.

Other checkpoints, full fine-tune only: base s1 test 0.1013 → 0.0558; r8 s0 0.0537 → 0.0423; r8 s1 0.0634 → 0.0477;
random init 4.81 → 0.182 after 35 epochs (solve 0.001, 1 of 1,024 accepted). r8 s0 at k = 10: 0.0537 → 0.0529
(GC_loss 0.07 against its own full fine-tune). Every full fine-tune's best lr sat at the low edge of its grid.

## Against the pre-registered expectations (proposal, "Expected numbers")

- Base GC_loss ≤ 0.15 at k = 100: **0.22**, above the prior. 0.4–0.7 at 1,000: **0.68**, inside. ≥ 0.9 at 30,000:
  **1.00**, inside. k50 between 300 and 3,000: the crossing is between 300 (0.42) and 1,000 (0.68), inside.
- GC_solve within 0.2 of GC_loss at every budget: **fails at k = 300 (0.42 vs 0.12) and 1,000 (0.68 vs 0.36)**; holds
  at 10, 100, 3,000. The pattern is the paper's "loss closes before solve rate does"; with one seed and 128 theorems
  the per-budget solve rates have wide intervals (not computed yet; intervals over problems come with run 2).
- Random init: compression after one epoch is positive even for the full fine-tune (it learns the format), as expected
  for the full model; the LoRA control points have not run.
- Wall clock: ~20 s per epoch instead of ≤ 90 s per run; the prior was wrong by ~4× (see proposal addendum).

## Raw samples read

26 theorem rows across base full, k = 3,000, k = 100 and random-init full (`runs/points/*/samples.jsonl`, printed in
the session on 2026-10-14). The accepted proofs are ordinary natural-deduction derivations in ND line format
(premises as `PR`, assumption boxes with `|`, `IMPI`/`ORE`/`NEGI` discharges); the incomplete ones stop with the
environment's reason (`binder mismatch`, `unbound`, `exact goal mismatch`, `formula`), most often inside a nested box.
k = 100 samples for the four theorems read were all incomplete; the random-init model produced no complete proof in
the rows read. Nothing looked like a scoring artefact: accepted counts per theorem range from 0/8 to 8/8 within a point.

## Selection effects and caveats

- Learning rate chosen on the validation split (never on test); six of the fifteen bests sit on a grid edge (flagged
  above), so by the proposal's own rule those budgets are rerun with a shifted grid before a fit uses them (run 2's
  grid shifts one step past each edge).
- Sampling failures are not random with respect to k: the four largest budgets and k = 30 are missing, so the solve
  column covers only k ≤ 3,000 plus full.
- One ladder seed, one mask seed, one random-init seed; no intervals yet; no independent recount yet.
