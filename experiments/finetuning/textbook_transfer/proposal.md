# textbook_transfer — do the elicit_frontier adapters carry over to the textbook problems?

Written 2026-10-14 (after `elicit_frontier` run 2, before any sampling here). Laptop CPU, $0. Workstream `finetuning`.
Charles, 2026-10-14: "can we first test the fine tuned models on the textbook problems? and the other scraped problems?"

## Question

`elicit_frontier` fine-tuned the Stage-1 base and the EI round-8 checkpoint on a stream of RL-found proofs of generator
theorems (`rl_targets`) the base never solved, at adapter budgets k = 10 … 100,000, and measured the gain on held-out
theorems of the same stream. This run scores a frozen subset of those adapters on problems from a different source: the
sealed 72 textbook problems and the scraped textbook sets of the `textbook-problem` workstream. The frontier told us how
many entries unlock the stream; this tells us whether what they unlock is the stream or something wider.

## Hypothesis

H-transfer. For the base, textbook solve rate rises with k and the k = 100,000 adapter recovers a non-trivial part of the
gap between the untrained base and the untrained r8 on the 72 (RL's generator-theorem proofs teach something the textbook
problems also need). For r8, every adapter scores below the untrained r8 on every set (the fine-tune narrowed it: in-stream
solve fell from 0.85 to 0.62–0.73 in `elicit_frontier/results.md`), so none of the r8 points is a gain.

Rival readings. (i) Base adapters gain nothing on textbook problems at any k while gaining 0.3 in-stream: the frontier
measured stream-specific fitting, not a capability. (ii) Base adapters gain on the easy scraped sets (v0, v1, lean_v2) but
not on the 72: the stream covers the short textbook forms only.

## Models (frozen before the run; `models.json` carries checkpoint and adapter md5s, best lr, edge flag, in-stream solve)

20 models = 2 checkpoints (base `stage1_best12_s{s}_b1200.pt`, r8 `la_T1_best12_s{s}_r8.pt`) × 2 ladder seeds × {untrained,
mask-0 adapter at k = 100, 1,000, 10,000, 100,000}. Each adapter is the best-validation learning rate of its point in run 2
(2-lr grid, so every best sits at a grid edge; flagged in `models.json`, as in `results.md`). The full fine-tunes are not
included: their 38 MB states were dropped from the Kaggle tarball and are not on Kaggle (`kaggle kernels files`, 2026-10-14);
k = 100,000 (loss gap closure 0.97–1.00) stands in for the ceiling. Mask seed 1 and the random-init control are left out
(control: 0 complete proofs at every budget). Nothing is selected on any evaluation set; every model in the list is reported.

## Sets (inputs of `experiments/textbook-problem/eval_dan_best_state/inputs/`, the same files Dan's r8 models were scored on)

| set | n | split |
|---|---|---|
| textbook72 | 72 | sealed; inputs and outputs only in the gitignored `docs/textbook-problem/textbook72/`; aggregate numbers only |
| v1 (Roy, Carr) | 80 | test split |
| hand14 | 14 | test split |
| batch3 | 21 | test split |
| derived_plain (13 non-prefix nuances, plain sequents) | 132 | test split; Lean solve only, no structural nuance checks |
| v0 (forall x, Carnap) | 104 | seed split (allowed for fine-tuning in the plan; never used by `elicit_frontier`) |
| lean_v2 | 50 | seed split (same) |

Leak audit (`audit.json`, `code/finetuning/audit_streams.py --extra`, curry-aware renaming classes, 2026-10-14): the six
`elicit_frontier` stream files (s0, s1 × train/val/test) have 0 renaming-class matches with every set above, the fork test
files, Dan's held-out and transfer sets. Selection to name: the stream's theorems are the ones RL reached (as in the frontier
proposal); the 72 and the scraped sets were chosen by the `textbook-problem` workstream, not by anything here.

## Protocol

`code/finetuning/eval_textbook.py` (new; it attaches the LoRA modules exactly as `lora_frontier.py` does and copies the saved
A/B tensors in, asserting budget, mask seed and checkpoint name): 8 proofs per problem at temperature 0.8, Dan's
`state_sample.env_generate` with gate off, 48 environment steps, 256 tokens per action, sampling seed 0, batch 256, CPU
(the frontier's own sampling protocol, so in-stream and textbook rates are on one footing; Dan's r8 numbers in
`eval_dan_best_state` were k = 32 at temperature 1.0 and are quoted only as context). Judged once afterwards by Lean 4.35.0
through `code/finetuning/judge_samples.py` (pinned `lean_tools`; Lean alone decides). Headline per (model, set): avg solve rate
= mean over problems of accepted/8, with a 95 % interval over problems; any-of-8 secondary. For the 72: also the count of
problems the untrained checkpoint solved 0/8 and the model ≥ 4/8 (emergence rule, aggregate only). Each set is scored once;
nothing is re-sampled.

Check before the run: the sampler reproduces the frontier's in-stream number for one adapter (base s0 k = 1,000 m0 on
`stream_new_test`, frontier 0.107 at 8 samples on a T4; CPU sampling RNG differs, so agreement within the per-point
mask-seed spread of 0.06 is the bar).

## Expected numbers (written before the run)

| model | textbook72 avg solve | v1 / v0 / lean_v2 avg solve | hand14 |
|---|---|---|---|
| base untrained (both seeds) | 0.08–0.25 | 0.05–0.25 | 0 |
| r8 untrained | 0.30–0.45 (Dan's s0 r8: 0.371 at k 32, T 1) | 0.30–0.45 | 0 |
| base k = 100 | within 0.03 of base untrained | same | 0 |
| base k = 100,000 | base + 0.2 to 0.6 of the (r8 − base) gap | same direction | 0–1 of 14 |
| r8 adapters, every k | r8 untrained − 0.03 to − 0.12 | same | 0 |

Monotone in k for the base on the 72 in both seeds (k = 100 ≤ 1,000 ≤ 10,000 ≤ 100,000, ties allowed within 0.02).

## What we conclude

- Base k = 100,000 recovers ≥ 0.5 of the gap on the 72 in both seeds: the stream's gain is a transferable capability;
  the frontier's k50 is a number about textbook-relevant capability and the next run adds the third seed.
- 0.2–0.5: partial transfer; report the per-set picture and look at which scraped sets move (rival ii).
- ≤ 0.2 on the 72 and the scraped test split: the frontier measured stream fitting (rival i); the write-up says so and
  M1 is quoted as an in-stream number.
- Any r8 adapter above the untrained r8 by more than 0.03 on the 72: unexpected; check the adapter file and the untrained
  baseline before reading it.

## Budget and stop rule

No money: laptop CPU, two models at a time with 3 threads each; smoke test 32 samples in 5 s, so ≈ 15–30 min per model and
≈ 4–6 h in all. Order: the four untrained checkpoints, then base adapters (s0 then s1), then r8 adapters, so an early stop
leaves the baselines and the base frontier. Stop if a model takes more than 90 min, if Lean fails to launch, or if the
pre-run check fails. `status.md` ends DONE or QUARANTINE. The reviewer recount runs before any number enters a conclusion.
