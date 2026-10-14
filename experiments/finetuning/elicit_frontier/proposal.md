# elicit_frontier — how many random adapter entries unlock never-solved proofs, before and after RL

Written 2026-10-13, before any run. Kaggle free GPU, $0. Workstream `finetuning`, measurement M1, following the protocol
of Donoway et al., *Quantifying Elicitation of Latent Capabilities in Language Models* (NeurIPS 2025; summary in
`docs/finetuning/literature_hypotheses.md`), scaled to our 9.56M-parameter model and to Charles's choices of
2026-10-13: budgets 10 to 100,000 (the paper's first nine log-spaced points), two ladder seeds, two mask seeds.

## Hypothesis

H-frontier. Elicited performance on proofs the Stage-1 base never wrote rises logistically with the logarithm of the
number of randomly chosen trainable adapter entries, and the curve for the RL checkpoint (EI round 8) sits to the left
of the base's: fewer entries reach the same fraction of the full-fine-tune gap, because RL has already moved the
model toward those proofs. The randomly initialised control needs orders of magnitude more entries for any gap closure
(the paper's teaching signature), and its first-epoch MDL compression stays flat where the pretrained models' rises.

Rival readings. (i) The base and r8 frontiers coincide once each is normalised by its own gap: RL changes the ceiling,
not how accessible the proofs are. (ii) The frontier is flat up to 10,000 entries for every checkpoint: at this model
size the paper's few-parameter regime does not exist and the proofs are taught, not elicited. (iii) Loss-based and
solve-rate-based gap closure disagree: the loss frontier moves while sampled proofs stay wrong, which the paper reads as
learning rather than eliciting.

## Data (`code/finetuning/edl_stream.py --splits train:256,val:128,test:128 --streams new --judge lean`)

One never-solved stream per ladder seed s ∈ {0, 1} (s2 built too, held back): `rl_targets` theorems the seed-s base did
not solve in ladder round 1 (32 samples), proofs from the donor ladder (seed (s+1) mod 3) at round 8, one proof per
theorem; 256 train, 128 validation, 128 test. Every proof accepted by Lean 4.35.0 through the pinned `lean_tools` (the
ND verifier agreed on all but one, which Lean accepted; `data/s<seed>/manifest.json`); 0 renaming-class matches with
the sealed 72, the fork test files, validation_36, the textbook test split, the derived rows, or Dan's held-out and
transfer sets (`data/audit.json`). Selection to name: the theorems are the ones RL eventually reached.

## Method (`code/finetuning/lora_frontier.py`; kernel `kaggle/frontier_kernel.py`)

- Adapters: LoRA rank 8 (A Kaiming-uniform, B zero) on all 24 block linears (qkv, proj, fc1, fc2 × 6 layers); pool
  270,336 entries. Budget k: k entries chosen uniformly from the pool with the mask seed; everything else frozen through a
  gradient mask; AdamW (β .9/.95, wd 0), clip 1, constant lr, 8 proofs per step; validation loss after every epoch; stop
  after 2 epochs without improvement (the paper's generative rule), cap 60; best-validation adapter kept; a check that
  only masked entries moved. The paper's selection has a built-in quirk we keep: with B at zero, a selected entry of A
  has zero gradient until an entry in the same row of B moves, so the effective count is below k. Reported as such.
- Budgets 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000. Full fine-tune (all 9.56M weights) once per
  checkpoint as the gap-closure ceiling, not a frontier point.
- Checkpoints: base and r8 for ladder seeds 0 and 1; randomly initialised ALiBiGPT (same config, init seed 0) on seed 0's
  streams as the teaching control.
- Hyper-parameters: per-budget learning-rate grid of four, batch and weight decay fixed (the paper searches up to 250
  trials per budget; we cannot): k ≤ 100 {3e-2, 1e-1, 3e-1, 1}; 300–3,000 {1e-2, 3e-2, 1e-1, 3e-1}; ≥ 10,000 {1e-3, 3e-3,
  1e-2, 3e-2}; full {1e-4, 3e-4, 1e-3, 3e-3}. The best validation loss picks the point; a best at a grid edge is flagged
  and the grid is widened before any conclusion rests on that point. Selection effect: the learning rate is chosen on
  the validation split; nothing is chosen on test.
- Frontier value per (checkpoint, budget) = best over mask seeds and learning rates, as the paper defines f(p); the
  spread over the two mask seeds is reported next to it.
- Sampling: for the best run of every point, 8 proofs per test theorem at T 0.8 through Dan's `env_generate` (gate
  off), judged locally by Lean 4 (`code/finetuning/judge_samples.py`, `lean --version` recorded); avg solve rate (mean
  over theorems of accepted/8) is the headline, pass@8 secondary.
- Points: 2 seeds × 2 checkpoints × 9 budgets × 2 masks = 72, + 18 control, + 5 full fine-tunes = 95 points, 380 training
  runs, 95 sampling runs. One Kaggle session; two workers when two GPUs are present; ordering: full fine-tunes, then
  mask 0 everywhere, then mask 1, so an early stop leaves a complete mask-0 frontier.

## Measures

1. Loss gap closure GC_loss(k) = (test0 − test_k) / (test0 − test_full) on the 128 test proofs (nats per action token).
2. Solve gap closure GC_solve(k) = (solve_k − solve_0) / (solve_full − solve_0) on the same 128 theorems (avg solve
   rate at 8 samples), and the raw avg solve rate.
3. First-epoch MDL (bits, each training batch coded before its update, each proof seen once) and compression
   Δ_k = MDL_0 − MDL_k against the frozen model's codelength on the same tokens.
4. From the generalised logistic fit in log k to the frontier points: k50 and k90 per checkpoint, with a leave-one-out
   bootstrap interval as in the paper (nine points, so the interval is wide; reported, not hidden).

## Expected numbers (one-seed priors from the step sweep and edl_mock; the paper's ranges for a 1B model are 10–100 entries for
50 % on multiple choice and 10⁴ for 50 % on reasoning traces)

- Base: GC_loss ≤ 0.15 at k = 100, 0.4–0.7 at 1,000, ≥ 0.9 at 30,000; k50 between 300 and 3,000.
- r8: k50 at least 3× smaller than the base's in both ladder seeds; GC_loss at k = 100 ≥ 0.3.
- Random init: GC_loss ≤ 0.1 for every k ≤ 100,000 against its own full fine-tune, and compression ≤ 0 (no learning in
  the first epoch) up to 10,000.
- GC_solve tracks GC_loss within 0.2 at every budget for base and r8 (elicitation signature); a budget where GC_loss ≥
  0.5 and GC_solve ≤ 0.2 is the paper's "learning, not eliciting" divergence and is reported as such.
- Mask-seed spread of GC_loss ≤ 0.1 at k ≥ 1,000.
- Wall clock: ≤ 90 s per training run and ≤ 60 s per sampling run on a T4, ≈ 7–8 GPU-hours total, under 5 h with two
  workers; the kernel stops dispatching at 10 h.

## What we conclude

- r8's frontier left of the base's in both seeds, control flat: RL made the proofs cheaper to unlock; k50(base) and
  k50(r8) become the plan's M1 numbers (two seeds: signs of life by CLAUDE.md; a third seed is the next run).
- Frontiers coincide after normalisation: RL changed the ceiling, not accessibility; report k50 per checkpoint and the
  gap sizes, and move M1's weight to the full-fine-tune gap itself.
- Flat frontiers for every checkpoint below 10,000: the few-parameter regime is absent at this scale; report it and test
  the attention-only adapter variant the paper found most efficient before widening the budget range.
- Any point with best lr at a grid edge: rerun that budget with the grid shifted before it enters a fit.

## Budget and stop rule

Kaggle free quota, planned ≤ 8 GPU-hours, $0 (hours to `docs/finetuning/spend.md`). Kernel stop rules: 10 h; 3
consecutive failed points; NaN runs are dropped from the lr grid and counted. `status.md` ends DONE or QUARANTINE with
counts. Nothing is chosen on the test split; every point, every seed and every edge flag is reported.

## Addendum 2026-10-14 (after run 1, before run 2) — written before the resume was pushed

Run 1 (kernel version 2, two T4s) attempted 15 points in 3.62 h and was quarantined by the "3 consecutive failed points"
rule. Every failure was the sampling step at batch 1024 running out of the T4's 15 GB after training had finished;
training itself failed nowhere (`status.md`, `kaggle_output/`). Timing was ~4× the prior: ~20 s per epoch on a T4 (32
steps of batch 8 plus the validation pass), and small-k runs crawl to the 60-epoch cap because validation loss keeps
improving by ~5e-5 per epoch. The 95-point grid would need ≈ 46 GPU-h, not 7–8. Charles pre-authorised cutting the
grid if the full fine-tunes took more than ~5 min each (they took 6–10 min per point). Changes for run 2, all in
`kaggle/frontier_kernel.py` (`RUN2_GRID`, `RAND_BUDGETS`, `RAND_MASKS`) and `code/finetuning/lora_frontier.py`:

- Sampling halves its batch and retries on CUDA out-of-memory (1024 → 512 → … → 32); the batch used is recorded.
- Two learning rates per budget instead of four: the best of run 1's base s0 mask-0 sweep and its better neighbour, one
  step past the edge where the best sat on the edge: k 10, 30 {1, 3}; 100 {0.3, 1}; 300 {0.1, 0.3}; 1,000 {3e-3, 1e-2};
  3,000 and 10,000 {3e-2, 1e-1}; 30,000 {3e-3, 1e-2}; 100,000 {1e-3, 3e-3}; full {3e-5, 1e-4}. Selection effects: the
  grid was chosen on base s0 mask-0 validation losses (never on test); the five base s0 mask-0 points that finished in
  run 1 (k 10, 100, 300, 1,000, 3,000) keep a best-of-4 lr, every other point gets best-of-2; the edge rule still
  applies (a best at the new edge is flagged and that budget rerun before a fit uses it).
- Random-init teaching control at budgets 100, 3,000 and 100,000 on mask 0 only (3 points instead of 18); its full
  fine-tune (run 1) stands.
- Points: 72 frontier + 3 control + 5 full = 80; 160 training runs; ≈ 20 GPU-h left after run 1 (7.2 GPU-h), inside the
  10 h dispatch stop on two T4s; a second resume picks up whatever is still pending.
- Kernel hygiene: code snapshot under /tmp (a `code/` directory in /kaggle/working made Kaggle's post-run notebook
  export crash and mark the session ERROR), LoRA adapters kept in the output tarball so a resumed point only re-samples.

Expected numbers, stop rules and conclusions are unchanged. Run-1 numbers (base s0 mask 0, loss gap closure 0.05 / 0.06
/ 0.22 / 0.42 / 0.68 / 0.79 / 0.97 / 1.00 / 0.99 at k = 10 … 100,000; Lean solve 0.006 / 0.031 / 0.039 / 0.113 / 0.182
at k = 10, 100, 300, 1,000, 3,000 against 0.313 for the full fine-tune) were seen before this addendum was written and
are reported as such in `results.md`; they did not change the hypotheses or the thresholds above.

### Addendum 2 (2026-10-14, before run 2): fp16 training

Measured on the laptop: batch preparation is 3 ms per step and a "batch of 8 proofs" expands to ~124 state sequences of
~193 tokens (≈ 24k tokens per step), so the T4's 20 s epoch is fp32 matmul time, not overhead. Run 2 trains under fp16
autocast with a GradScaler (`lora_frontier.py`, `--no_amp` restores fp32); a batch whose fp16 forward loss is not finite
is recomputed in fp32 before the NaN rule applies, and a step whose scaled gradients overflow is skipped by the scaler.
Every reported loss (train0/val0/test0, per-epoch validation, final test and train, codelength) is still computed in fp32,
so run-1 and run-2 numbers stay on one scale. Check built into run 2: it retrains seven run-1 points at their run-1 best
lr (base s0 k = 30, 10,000, 30,000, 100,000 and the three full fine-tunes); their fp16 validation losses are compared
with run 1's fp32 values (`runs/points/*/lr*.json`) before any run-2 number is used, and a difference above 0.002 nats
on any of them sends run 2 back to fp32. Expected speed-up 3–5× on training; run 2 ≈ 3–5 GPU-h.
