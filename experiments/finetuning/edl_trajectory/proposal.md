# edl_trajectory — prequential EDL against EI round, three seeds × three orderings (plan F2, cheap version)

Written 2026-10-12, before any run. Kaggle free GPU (T4 ×2 or P100), $0. Workstream `finetuning`, measurement
M2. Follows `edl_mock` (one seed, one ordering: base 4.81 > r2 1.73 > r4 0.34 > r8 0.15 bits/example on the
never-solved stream, with r2/r4/r8 sharing the same starting held-out loss), which this run either confirms
with the seeds and orderings a comparison needs, or not.

## Hypothesis

H-EDL (same as `edl_mock`). Under the fixed fine-tuning algorithm A, the excess description length per
example of a stream of verified proofs of theorems the Stage-1 base never solved falls monotonically with the
amount of EI, base > r1 … > r8, in every ladder seed, and the fall is not explained by the starting held-out
loss (the ratio EDL ÷ (block-0 cost − L_test) falls with round too). On the control stream the base already
solves, EDL stays small (≤ 1.5 bits/example) and does not order by round.

Rival readings. (i) The `edl_mock` ordering was one draw: with three orderings of the stream the
between-ordering spread is as large as the between-round differences. (ii) It was one seed: another ladder
seed, with its own never-solved set and donor proofs, does not reproduce the order.

## Data (built by `code/finetuning/edl_stream.py`; `data/s<seed>/manifest.json` carries md5s and counts)

Three stream pairs, one per ladder seed s ∈ {0, 1, 2}. Stream **new_s**: `rl_targets` theorems the seed-s base
did not solve in ladder round 1 (32 samples, T 0.8, i.e. absent from `found_1_s{s}`) and the donor ladder
(seed (s+1) mod 3) solved by round 8; one proof each, the first in the donor's `found_8`, so no seed-s
checkpoint trained on the exact string. Stream **ctrl_s**: theorems the seed-s base did solve in round 1,
proofs from the donor's round-1 file. 128 train + 128 held-out per stream; every proof admitted by the pinned ND verifier at build and, after the
scoring rule changed to Lean on 2026-10-13, re-judged by Lean 4.35.0 through the pinned `lean_tools`: all 1,536
accepted, 0 disagreements with ND (`data/s<seed>/lean_judge.json`, `manifest.json` → `lean_judge`); every prompt audited by renaming class against the sealed 72, the test prompt files and
validation_36 (matches dropped and counted only). s0 is `edl_mock`'s pair (same md5s); s1 and s2 built today.
Second audit (2026-10-13, `data/audit_testsplit.json`): the same renaming-class check against the textbook test split
(candidate_v1 94, hand-proved 14, batch 3 21, derived 232) and Dan's `heldout` (5,000) and `transfer` (1,638):
0 matches in every new stream and every training file; s0's control held-out split has one twin of a Dan held-out
theorem and one of a transfer theorem (never trained on; kept, noted).
Selection to name: the new streams contain only theorems RL eventually reached (donor solved by r8), so they
say nothing about theorems RL never reaches. The three new streams are not disjoint: pairwise they share 39–49
of their 256 theorems (different bases fail on overlapping sets), with different donor proofs.

Orderings: `--order_seed o` ∈ {0, 1, 2} permutes the 128 training examples before prefixing, so the prefixes
{8, 16, 32, 64} hold different theorems; the held-out 128 are fixed.

## Method (`code/finetuning/edl_mock.py`, now with `--device`, `--order_seed`, `--save`; recipe unchanged)

Prefixes n ∈ {0, 8, 16, 32, 64, 128}; for each n reload the starting weights, train on the first n examples
(AdamW all weights, batch 8 proofs, lr 3e-4 constant, 2 passes, clip 1), code the next block on action tokens
with a fixed renaming seed per block; θ* = A on all 128; L_test on the held-out 128; EDL = Σ block nats −
stream tokens × L_test, in bits per example. Also kept per block: bits/example and held-out loss.

Grid, run by the Kaggle script kernel `kaggle/edl_f2_kernel.py` (pushed with `kaggle kernels push -p
experiments/finetuning/edl_trajectory/kaggle`): for each seed s, checkpoints base and r1–r8 (9) × orderings
{0, 1, 2} on new_s = 27; plus base and r8 on ctrl_s at ordering 0 = 2. **87 runs**, dispatched ordering-0
first across every (seed, round) so an early stop still leaves one complete ordering. Each run re-verifies the
md5 of its checkpoint and stream files against the dataset manifests before starting. Outputs: one JSONL per
run (block rows + final row), `status.md`, `summary.json`, `runs.tar.gz` under `/kaggle/working/edl_trajectory/`,
pulled into `runs/` here afterwards.

Inputs are two private Kaggle datasets: `cyulater123/nd-rl-dan-inputs` (Dan's checkpoints and worktree at
0c492902, md5s in `MD5SUMS.txt`) and `cyulater123/nd-rl-code-streams` (our code at the commit named in its
folder, the six stream files and manifests). The kernel runs under the Kaggle image's Python (torch with CUDA
preinstalled) instead of our uv venv; `edl_mock.py` imports only torch and Dan's modules, and each run row
records `torch.__version__` and the device (see `docs/finetuning/questions.md` 11).

## Expected numbers (from `edl_mock`, 1 seed, 1 ordering; bits per example on new_s, mean of 3 orderings)

- base 3–6; r1 2–4; r2 1–2.5; r4 0.2–0.8; r8 0–0.5, in that order within every seed (Spearman ρ over the nine
  checkpoints < −0.8 for each of the three seeds).
- Between-ordering spread (SD over the 3 orderings, same seed and round) ≤ 1 bit/example for base, ≤ 0.3 for
  r4–r8; i.e. smaller than the base − r8 gap (≥ 3 bits) in every seed.
- Starting-loss ratio EDL ÷ (block-0 − L_test): base ≈ 0.5, falling to ≤ 0.1 by r4, in every seed.
- ctrl: base and r8 both ≤ 1.5 bits/example, no consistent sign of (r8 − base) across seeds.
- Wall clock: ≤ 3 min per run on a T4 (edl_mock took 8–13 min per run at 2 CPU threads), so ≤ 4.5 GPU-hours on
  one GPU and ≤ 2.5 h with two workers; the kernel stops dispatching at 6 h.

## What we conclude

- Order holds in all three seeds and the ordering spread is below the round differences: M2 is a usable
  measurement at this scale with 3 orderings; next are the GRPO arms and the replay-only control (dataset v2
  with `gb_*` and `rc_*` checkpoints), the from-scratch learner, and the per-block signature plot of F3.
- Order holds on the mean but ordering spread ≥ round differences for rounds ≥ r2: report only base vs r8 and
  raise to 5 orderings or n = 256 before any round-by-round claim.
- Order fails in a seed (ρ > −0.5), or ctrl orders by round: inspect that seed's 20 worst-coded proofs and its
  stream manifest first (stream construction or algorithm A), before any reading about RL.

## Budget and stop rule

Kaggle free GPU quota (≈ 30 h/week): planned ≤ 5 GPU-hours, $0, recorded in `docs/finetuning/spend.md` as
hours. Stop rules in the kernel: stop dispatching after 6 h; stop after 3 consecutive failed runs; a run that
logs NaN fails its final row and counts as failed. `status.md` then ends `QUARANTINE` with the counts, and the
finished runs are still pulled and reported as partial. Nothing is tuned on the held-out split; every run is
reported.

## Addendum 2026-10-15 (before the rerun) — grid cut to 2 seeds × {base, r2, r4, r8}, two shard kernels

The 2026-10-14 session (kernel version 1, pushed 03:22Z) was lost without output (`status.md`: machine lost and re-queued at
06:33Z, restart died at 16:18Z on Kaggle's dataset-mount failure; no EDL numbers exist from it). Charles's decisions for the rerun,
2026-10-15: match the frontier's ladder seeds (0 and 1; seed 2 dropped, its streams kept) and measure four of the nine
checkpoints, base, r2, r4 and r8 (the `edl_mock` points), at all three orderings; controls unchanged (base and r8 on ctrl_s at
ordering 0). **Grid: 2 × 4 × 3 + 2 × 2 = 28 runs**, 14 per seed. One shard kernel per seed (`kaggle_shards/s{0,1}/`,
`ND_SEEDS` set by `sync.sh`; `ND_ROUNDS` default `base,2,4,8`), pushed shard 0 first and shard 1 about five minutes later, both
within Kaggle's two-session limit; each shard's ordering-0 runs dispatch first. Recipe, measures and stop rules unchanged.
Expected: per-run wall time ≈ 14 min on a T4 (the frontier measured T4 training at ≈ 4× the laptop estimate behind the original
2.5 h plan; a run above 30 min triggers a re-cut before any conclusion), ≈ 1.7 h per shard on two workers, ≈ 3.3 h of quota
charged (T4×2 sessions count 1 h/h), 20.8 h of the weekly 30 h available at 02:50Z. Expected numbers unchanged: EDL on new_s
monotone base > r2 > r4 > r8 in both seeds (seed-0 prior 4.81 / 1.73 / 0.34 / 0.15 bits per example from `edl_mock`), between-
ordering spread below the between-round steps, ctrl_s ≤ 1.5 bits per example without a consistent order. Conclusions as in the
original proposal, now over four rounds; with 2 seeds the result is "signs of life" (CLAUDE.md), the third seed a later run.
Code-snapshot note: `code/finetuning/edl_mock.py` is unchanged since f24acf4, so the dataset's current snapshot runs the same code.
