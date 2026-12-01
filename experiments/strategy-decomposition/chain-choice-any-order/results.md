---
written_on: 2026-12-01
written_by: agent:claude
---

# Chain-choice with premises cited in any order: results of `cc-r5-anyorder-1`

**Status: closed. Run complete 2026-12-01T06:15Z; independent reviewer recount verdict PASS WITH CORRECTIONS** (`review/review.md`, `review/recount.py`, `review/recount.json`: the reviewer's own parser reproduced every aggregate in `summary.json` and `comparison.json`, every per-prompt and per-attempt label of this run and of `cc-r5-1`, re-rendered all 9,875 finished attempts from their steps, and re-checked 456 verdicts with the laptop's Lean 4.36.0, all agreeing; the two corrections are to the wording of this file and are applied below). Numbers are therefore both the executor's counts from `chain_choice_anyorder.py` and the reviewer's. Pre-registration: `proposal.md` (agent:codex, 2026-12-01) and the frozen inputs, evaluator and launch command in commit `a6df667c`, before any paid readout; attempt 1 failed in the pod shell before any readout and the retry used a rebundled worker whose scientific files are byte-identical (`status.md`, commit `2f079277`).

## Headline

Relaxing the premise-order rule removed the early stops but produced no intended chains. Over 73,728 free proofs (9 checkpoints × 256 prompts × 32 attempts) the environment accepted the first action in 95–100 % of attempts (79 % on seed 1's replay checkpoint), against 0–93 % under the strict rule; this is the environment's syntactic acceptance, which admits a premise copy with the wrong formula (10,103 of the 70,814 accepted first actions, 14.3 %, are such copies and Lean rejects them; counting only correct declarations, the round-5 expert checkpoints open 73.1 %, 87.7 % and 84.0 % of attempts and the arms 85.5 % / 81.6 % / 79.1 %); 9,875 attempts (13.4 %) reached the end of a proof; Lean accepted 262 (0.36 %); **zero** used the intended two-step forward chain, in any arm, on any seed. The registered prediction (at least 90 % of first actions pass, fewer than 1 % accepted intended chains) holds, and by the proposal's own reading the RL comparison therefore has no resolution: the expert-minus-replay contrast on the primary outcome is exactly zero with a zero-width interval, and on solve rate it is 0.0000 [−0.0044, +0.0043] (per seed +0.0002, +0.0061, −0.0063).

What the models do instead: 84 % of attempts declare exactly one premise (h3 or h1 in 96 % of cases, whatever formula sits there; the first declared premise is the useful branch's own implication or the argument premise both branches share in 38.4 % of attempts, 28,323 of 73,728, and one of the two implications exclusive to the useful branch in 38.0 %, 28,045; chance is 40 % for either pair) and then cite lines that were never declared (45 % of all attempts end on `unbound`), as if the full five-line declaration block were present. The 262 accepted proofs are case analyses on the disjunctive common fact that reach a goal which is a weakening of it; none applies an implication to the result of another.

## What ran

Same 256 prompts (64 groups × two wirings × two goals) and the same nine frozen checkpoints as `cc-r5-1` (seeds 0–2 × holdout Stage 1, expert iteration round 5, replay-only round 5; hashes in `data-manifest.json`). The evaluator subclasses the pinned environment at run time: a premise may be declared once, at top level, before the first inference, in any order; every other rule is the pinned one. Sampling used the registered settings (temperature 1, sampling seed 1000, batch 512, 48 steps, 256 tokens per action) and the same job order and per-attempt name offsets as `cc-r5-1`. Lean 4.36.0 (commit 611c117b) judged the literal generated text against the original theorem. The strategy labels follow the actual premise names. The two-candidate scores were reused from `cc-r5-1` (nine `choices.jsonl` readouts verified against their completion markers on the pod); they are unchanged by design (q = 0.48–0.52 per checkpoint).

One A100-SXM4-80GB pod at $2.19/h. Attempt 1 (pod `c43wrcext0ncq9`, 0.124 h) died in the pod shell on a quoting bug in the worker's manifest-reading line before any readout; attempt 2 (pod `oyx2ieig1aznpi`, 0.257 h) ran all nine cells in 7 minutes of sampling after 8 minutes of toolchain setup. Both pods self-terminated and the launcher confirmed removal. Elapsed bounds 0.381 h ≈ $0.83 against the 1 GPU-hour / $2.50 cap; console figures are added to `spend.md` when Runpod posts them.

## Per checkpoint: strict order (cc-r5-1) → any order (this run)

Fractions of the 8,192 attempts per cell (`comparison.json`, `per_cell`).

| Cell | First action accepted | Finished a proof | Lean accepted | Intended chain |
| --- | ---: | ---: | ---: | ---: |
| s0 stage1 | 0.912 → 0.974 | 0.089 → 0.102 | 0.0002 → 0.0001 | 0 → 0 |
| s0 expert-r5 | 0.151 → 0.997 | 0.041 → 0.131 | 0.0000 → 0.0006 | 0 → 0 |
| s0 replay-r5 | 0.652 → 0.997 | 0.134 → 0.197 | 0.0000 → 0.0004 | 0 → 0 |
| s1 stage1 | 0.000 → 0.976 | 0.000 → 0.064 | 0.0000 → 0.0044 | 0 → 0 |
| s1 expert-r5 | 0.017 → 0.948 | 0.001 → 0.060 | 0.0000 → 0.0066 | 0 → 0 |
| s1 replay-r5 | 0.024 → 0.788 | 0.002 → 0.048 | 0.0005 → 0.0005 | 0 → 0 |
| s2 stage1 | 0.934 → 0.971 | 0.135 → 0.144 | 0.0013 → 0.0013 | 0 → 0 |
| s2 expert-r5 | 0.714 → 0.996 | 0.084 → 0.225 | 0.0010 → 0.0059 | 0 → 0 |
| s2 replay-r5 | 0.908 → 0.996 | 0.046 → 0.233 | 0.0000 → 0.0122 | 0 → 0 |

The strict-order columns vary by checkpoint because a checkpoint that opens with `h1` passes the strict rule and one that opens with `h3` does not; under the any-order rule both pass, so the first-action column no longer measures anything about the chain.

## Arm means and contrasts (any order; 64 groups, 3 seeds)

Mean over groups of per-attempt rates, with 95 % intervals from 5,000 resamples of whole four-prompt groups (`summary.json`).

| Arm | First inference useful | First inference opposite | First inference other | No valid first inference | Solve rate | pass@32 | Intended chain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stage1 | 0.0000 [0.0000, 0.0001] | 0.0001 [0.0000, 0.0002] | 0.153 [0.119, 0.191] | 0.847 [0.809, 0.881] | 0.0020 [0.0002, 0.0044] | 0.013 [0.003, 0.026] | 0 |
| expert-r5 | 0.0026 [0.0003, 0.0057] | 0.0027 [0.0007, 0.0054] | 0.145 [0.102, 0.192] | 0.850 [0.801, 0.895] | 0.0044 [0.0014, 0.0082] | 0.031 [0.016, 0.050] | 0 |
| replay-r5 | 0.0053 [0.0011, 0.0117] | 0.0073 [0.0021, 0.0144] | 0.139 [0.103, 0.178] | 0.848 [0.805, 0.888] | 0.0044 [0.0007, 0.0092] | 0.018 [0.007, 0.034] | 0 |

| Contrast | Intended chain | Solve rate (per seed) | pass@32 | First inference useful |
| --- | ---: | ---: | ---: | ---: |
| expert − replay | 0 [0, 0] | 0.0000 [−0.0044, +0.0043] (+0.0002, +0.0061, −0.0063) | +0.013 [−0.003, +0.030] | −0.0026 [−0.0072, +0.0004] |
| expert − stage1 | 0 [0, 0] | +0.0024 [−0.0000, +0.0055] (+0.0005, +0.0022, +0.0045) | +0.018 [+0.007, +0.033] | +0.0026 [+0.0002, +0.0057] |
| replay − stage1 | 0 [0, 0] | +0.0024 [−0.0017, +0.0073] (+0.0002, −0.0039, +0.0109) | +0.005 [−0.008, +0.020] | +0.0052 [+0.0011, +0.0116] |

On the 24 groups untouched by either CPU pilot the intended-chain contrasts are also exactly zero (`comparison.json`, `untouched_intended_chain_contrasts`). Zero-to-half counts (prompts the Stage-1 checkpoint never solved and a round-5 checkpoint solves on at least 16 of 32 attempts): none for expert iteration on any seed; two for replay on seed 2; none for chains anywhere. Useful and opposite first inferences are rare and balanced within every arm (seed 2 expert 0.0078 vs 0.0079; seed 2 replay 0.0159 vs 0.0219), so free generation shows no goal-sensitive preference where the forced two-candidate score showed none either. Nearly all of them come from seed 2 (expert 64 + 65 of 65 + 66; replay 130 + 179 of 130 + 179), and the one contrast whose group interval clears zero, first-action acceptance expert minus replay at +5.3 points, comes entirely from seed 1 (+16.0 points; the other seeds within a point of zero): the paired group interval does not express variation across seeds.

## How the attempts fail

Across all 73,728 attempts: `syntax` 63,836, `done` 9,875, `truncated` 16, `step_cap` 1. Failure reasons: `unbound` 33,442, `Or.elim on non-or` 11,181, `binder mismatch` 8,184, `term` 2,755, `box on non-arrow` 1,735, `no semicolon` 1,470, `malformed` 1,339. Declarations before the first inference: none 3,139, one 62,149, two 8,438, three 2. First declared premise: `h3` 35,546, `h1` 35,036, `h2` 7.

Against the CPU pilot on 32 groups (1,536 paired attempts, expert checkpoints only: 98.6 % openings, 13.0 % finished, 0.33 % accepted, no chains), the full run's expert arm gives 94.8–99.7 % openings, 6.0–22.5 % finished, 0.06–0.66 % accepted and no chains; the pilot generalised.

## Raw samples

Twenty-five attempts were read with their verdicts and labels (attempt ids below are reproducible from the mirror):

- Accepted proofs (`s1/expert-r5 g17_w1_t0/24`, `s1/stage1 g35_w1_t0/12`, `s2/expert-r5 g43_w1_t0/14`, `s1/expert-r5 g17_w0_t0/25`, `s2/replay-r5 g55_w1_t1/17`): each declares one or two premises, then eliminates the disjunctive common fact by cases, closing each branch with a projection or an injection, and reaches a goal that follows from the common fact alone. `g55_w1_t1/17` first applies `h1` to `h3` (the opposite branch, labelled so) and then finishes by cases on `h3`; its first inference does not feed the conclusion.
- Finished but rejected (`s2/expert-r5 g49_w0_t1/3`, `g62_w0_t1/26`, `g09_w1_t1/14`, `s0/replay-r5 g59_w1_t0/11`): a declared disjunction "applied" to itself (`n18 n18`), an implication wrapped in `Or.inr` and then applied to the case hypothesis, an invented formula inside `Or.inl`; the environment accepts the shapes, Lean rejects the types.
- Unfinished (`s1/expert-r5 g27_w1_t0/8`, `s0/stage1 g17_w0_t0/4`, `s2/replay-r5 g10_w0_t1/25`, and twelve more across the failure reasons): after one declaration the model cites `n1`…`n6` as if five premises were in scope (`have n7 : Q := n6 n4` after declaring only `h1`), or opens `Or.elim` on the implication it just declared, or starts a `fun` binder on a non-arrow; a few break off mid-formula.

Nothing in the samples contradicts the counts; the labels match what the text shows.

## Against the pre-registration

| Registered | Observed |
| --- | --- |
| At least 90 % of first actions pass on the round-5 expert checkpoints | 99.7 %, 94.8 %, 99.6 % by the environment's acceptance (the registered reading); 73.1 %, 87.7 %, 84.0 % if the first action must also be a correct premise copy (2,184 / 457 / 1,263 mistyped copies per expert cell) |
| Fewer than 1 % of all attempts produce an accepted intended chain | 0 of 73,728 |
| Expert minus replay in percentage points per seed with a paired interval | 0.0 / 0.0 / 0.0 on chains; solve rate +0.02, +0.61, −0.63 points, interval [−0.44, +0.43] |
| A positive interval with a positive difference in all seeds supports an RL advantage | Not met on any outcome |
| If openings improve but chain counts stay near zero, the ordering rule explains early stops and the RL comparison has little resolution | This is the outcome |
| Report the full panel and separately the untouched groups | Both reported; both zero on chains |

## Interpretation and caveats

The strict-order stops were an artefact of the rule, not of the models' competence at the chain: with the rule relaxed, the models still do not produce the chain. The likeliest cause remains the one the `cc-r5-1` diagnostic found: every panel prompt has five premises, and no training problem (K12, holdout or RL pool) has more than three, so the models' habit of declaring a prefix of the premises and then reasoning over a fully declared state does not transfer. The any-order rule changes only which declarations are legal; it cannot teach the model to declare the premises it needs. Premise count, branch distractors and formula structure still change together across panels, so this run does not isolate them.

Caveats: the first attempt's shell failure cost 0.124 h but produced no readout; attempt 2 reran every cell from scratch with the same seeds. The reused two-candidate scores are the parent's and were not recomputed. One panel family of argument-role forward chains; no curried applications. Intervals are over groups, conditional on the three seeds.

## Files

- Run root (bucket and mirror): `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-anyorder-1/` and `~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1/` (`summary.json`, `comparison.json`, per cell `attempts.jsonl`, `attempts.lean.json`, `choices.jsonl`, `groups.jsonl`, seals, `worker.log`, environment files).
- Evaluator and fixtures: `code/strategy-decomposition/chain_choice_anyorder.py`, `code/tests/test_chain_choice_anyorder.py`; launch record `launch.md`; run history `status.md`.
- Commands: `chain_choice_anyorder.py summarize <mirror>` and `compare --run <mirror>`.

**Reviewer recount: PASS WITH CORRECTIONS** (2026-12-01T06:50Z; agent reviewer). Every number reproduced exactly (583 aggregates, 2,304 per-prompt rows, 147,456 per-attempt labels across both runs, 167 of 167 hash and seal checks, 456 of 456 Lean verdicts re-checked locally); the reviewer's own bootstrap draws move no interval end by more than 0.54 points and flip no sign. Corrections applied above: first-action acceptance is the environment's syntactic acceptance and the mistyped-copy counts and correct-copy rates are now stated; the 38.4 % figure now names its two premises; the seed concentration of the rare useful/opposite first inferences and of the first-action contrast is now stated. Not checked by the reviewer: checkpoint weight hashes (not local), the evaluator and sampler code (unopened by design), pod timing and spend.
