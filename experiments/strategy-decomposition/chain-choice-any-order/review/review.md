---
written_on: 2026-12-01
written_by: agent:claude (independent reviewer)
---

# Independent recount of `cc-r5-anyorder-1` (chain-choice, premises in any order)

**Verdict: PASS WITH CORRECTIONS.** Every number I could recount from the saved attempts and Lean verdicts reproduces the executor's: 583 aggregate quantities in `summary.json` and `comparison.json` (largest absolute difference 1.1 × 10⁻¹⁶), all 2,304 per-prompt rows of `comparison.json` and of the nine `groups.jsonl` files, all 73,728 per-attempt labels of this run and all 73,728 of the strict-order parent run, and every figure quoted in `results.md` that I could reproduce. The laptop's Lean 4.36.0 agrees with 456 of 456 recorded verdicts (200 random finished attempts plus all 262 accepted proofs). The corrections concern the text of `results.md`, not the numbers: (1) "first action accepted" is the environment's syntactic acceptance and includes 10,103 attempts (13.7 % of all attempts; 14.3 % of accepted first actions) whose first action copies a premise with the wrong formula, which Lean would reject; the registered "at least 90 % of first actions pass" therefore holds under the environment's acceptance but not if a passing first action has to be a correct declaration (expert checkpoints: 73.1 %, 87.7 %, 84.0 %); (2) the "first declared premise belongs to the useful branch in 38.4 %" figure counts the useful first application's two premises (its function and the common argument, which both branches share); the two premises exclusive to the useful branch give 38.0 %. Details below.

Files in this folder: `recount.py` (the code), `recount.json` (everything it computed, including the agreement tables and the per-attempt disagreement lists, all empty), `recount.log` (the run log). Nothing outside this folder was written; no git, pod or bucket command was run.

## What I read, and when (UTC, 2026-12-01)

Independence procedure: the counts were computed from the raw outputs before any executor summary was opened. The order was:

1. 06:20–06:33, before writing any code: `proposal.md` (this experiment), the parent `chain-choice/proposal.md` ("One test case", "Two readouts"), `status.md`, `launch.md`, `bundle.sha256`, `data-manifest.json`; under the run root `panel.jsonl`, `manifest.json`, `bundle.sha256sums`, `worker.status`, the environment file, and per cell `attempts.jsonl`, `attempts.lean.json`, `choices.jsonl`, `choices.complete.json`, `proofs.complete.json`; the same files of the parent run `cc-r5-1`; and the pinned Lean helper `code/textbook_problem/lean.py` with `lean_tools/lean_check.py` (needed for the re-check). The executor's per-attempt label fields (`first_choice`, `intended_chain`, `first_feeds_live_apply`, `first_action_ok`, `declared`) live in the same `attempts.jsonl` rows, so I saw them while inspecting raw traces; my labels do not use them, and they enter only the agreement phase.
2. 06:33–06:37: wrote `recount.py`, smoke-tested it on synthetic fixtures (in-order, out-of-order and reiterated intended chains, a detour, a dead chain, an opposite-only proof) and on one cell of each run, ran the full counts phase at 06:35. That run flagged five Lean-accepted proofs with an application my checker called ill-typed (`¬A` applied to `A`, giving `False`, a valid negation elimination); I added that case to the typing rule and re-ran at 06:37. The counts were final at 06:37:13.
3. After 06:37: opened `summary.json` and `comparison.json` (06:38), `groups.jsonl` (06:39; before that it was only hashed for the seal check), wrote the agreement phase of `recount.py` and ran it (06:40), then read `results.md` (06:42). Four aggregates quoted only in `results.md` (end states, failure reasons, declarations before the first inference, first declared premise), the two "useful branch" shares and the per-attempt comparison of name offsets with the parent run were added to `recount.py` afterwards (06:43–06:48) and are therefore recounts made after reading that file; they changed no previously computed number (the agreement phase re-derives every count and checks it against the file on disk; final `recount.json` written 06:48:51).
4. Never opened: `code/strategy-decomposition/chain_choice.py`, `chain_choice_anyorder.py`, `panel_report.py`, `score.py`, `proof_methods.py`, `worker.log`, the bucket.

## Method

**Inputs.** Run root `~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1/`, parent `~/.cache/nd-rl/chain-choice/cc-r5-1/`. Nine cells `s{0,1,2}/{stage1,expert-r5,replay-r5}`, 8,192 attempts each (256 prompts × k = 0…31; coverage verified per cell).

**Integrity (167 checks, 0 failed).** `panel.jsonl` SHA-256 equals `manifest.panel_sha256` and the parent's panel byte for byte; the run `manifest.json` (`cdff6dab…`) equals `experiments/…/data-manifest.json` and every proofs seal's `inputs.manifest`; the parent manifest's hash equals `manifest.parent.manifest_sha256`. Per cell: `attempts.lean.json.src_sha256` = SHA-256 of `attempts.jsonl` = the proofs seal's entry; the seal's hashes of `attempts.lean.json`, `groups.jsonl` (hashed, not opened) and `choices.jsonl` match; `choices.jsonl` is byte-identical to the parent cell's and its hash equals the choices seal, the proofs seal and `manifest.parent.choices[cell]`; `choices.complete.json` is byte-identical to the parent's; both seals' `checkpoint` equals `manifest.checkpoints[cell].sha256`; the seal records cell, phase `proofs`, order `any`; the Lean version string is 4.36.0 (commit 611c117b) and `literal_text` is true. The parent cells' `src_sha256` and seals also check. Of the 249 entries in `bundle.sha256sums`, the 42 that exist locally (the `code/` files and the `inputs/` copies under `artifacts/`) all match; the other 207 (fork, checkpoints) are not on this laptop. Every attempt has a verdict; `unfinished` holds exactly when `end != "done"`; `text` is present exactly for finished attempts; no finished attempt contains an environment-rejected step.

**Parsing.** My own formula parser (Lean precedence `∧` 35 > `∨` 30 > `→` 25, right-associative, `¬` prefix, redundant parentheses dropped; the prompt's `v & > ~` are mapped to `∨ ∧ → ¬`), an action parser for the twelve action shapes that occur (`have n : F := hK ;` premise copy, `:= nA ;` reiteration, `:= nA nB ;` application, `Or.inl`/`Or.inr`, `⟨ , ⟩`, `.1`/`.2`, `.elim`, `Classical.byContradiction ( fun hh => nA hh )`, `Or.elim nA ( fun ( n : A ) => by`, `( fun ( n : A ) => by`, `exact n`, `exact ( n : False )`), and a walker that replays the recorded steps with the environment's canonical naming (the i-th name bound in a scope is `n{base+i}`; a frame's names are released when its `exact` closes it, so the second `Or.elim` binder reuses the first's name) and re-inserts the tokens the environment adds (the second-branch opener, the `) ;` closers, the `( n : False )` ascription in negation frames). Re-rendering every finished attempt from its steps reproduces the recorded `text` token for token in all 9,875 finished attempts of this run and all 4,368 of the parent; the executor's `declared` field equals the walker's declaration order in all finished attempts. The `.1`/`.2`/`.elim` suffixes are separate tokens in the actions and fused in the text, and the first action's `have` name is the model's (the environment renames it); both are handled.

**First-inference label** (`recount.py: first_inference`). Walk the top-level actions; skip a premise copy whose formula equals the cited premise's and a reiteration whose formula equals its reference's. The next action is the first inference: `none` if the environment rejected it, if it is malformed, if it cites an unbound name, if its written formula is not what the rule yields from the cited formulas, if it is an `exact`, or if the attempt ended first (this includes a copy with a wrong formula, which is not a correctly restated premise); `useful` if it is a well-typed application of the useful branch's function premise to its argument premise (premise identity followed through reiterations); `opposite` likewise for the other branch; `other` for any other well-typed inference. A by-references-only variant (ignoring typing) is kept to explain disagreements; none arose.

**Intended chain** (`chain_from_walker`), for Lean-accepted proofs only: replay the literal text, take the dependency closure of the node cited by the final top-level `exact` (through reiterations, both `Or.elim` branches, implication and negation frames), and credit the chain when that closure contains an application whose function is the exit premise and whose argument, through reiterations, is an application of the useful function premise to the useful argument premise. Also checked: no accepted proof contains a step my type checker calls invalid (0 of 262 after the negation-elimination fix).

**Aggregation.** Per group (128 attempts; pass@32 over its 4 prompts), then the mean over the 64 groups per cell; arm means are the mean of the three cells. Contrasts are paired per-group differences within a seed, reported per seed and as the three-seed mean, with 95 % percentile intervals from 5,000 resamples of whole groups, once with the executor's draws (`numpy.random.default_rng(3701).integers(64, size=(5000, 64))`) and once with my own (`default_rng(20261130)`); the untouched-group analysis uses the 24 groups in `manifest.json["pilot_groups"]["untouched"]` and `integers(24, size=(5000, 24))`. The executor's extra metrics (`solves_X`, `chains_X`, `q`, `all_four`) were recounted the same way in the agreement phase (`q` and `all_four` from `choices.jsonl`: group mean of `q`, and whether `q > 0.5` on all four prompts).

**Lean re-check.** 200 finished attempts drawn uniformly across the nine cells (`random.Random(20261130)`; 194 recorded rejected, 6 accepted) plus all 262 accepted attempts, re-judged on the laptop with `lean.statement(prompt) + " " + text` through `lean.lean_check.check_theorems` (Lean 4.36.0, arm64-apple-darwin, commit 611c117b; `lean_tools/MANIFEST.json` verified), run from the repository root with `ND_OFFLINE=1`.

## Results of the recount

### Per cell (any order; n = 8,192 attempts each)

| Cell | First action accepted | of which correct copy / mistyped copy / inference | Finished | Lean accepted | pass@32 prompts (of 256) | First inference useful / opposite / other / none | Intended chain | Accepted, by first choice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| s0/stage1 | 7,980 (97.41 %) | 6,225 / 1,746 / 9 | 839 (10.24 %) | 1 (0.01 %) | 1 | 0 / 1 / 705 / 7,486 | 0 | other 1 |
| s0/expert-r5 | 8,171 (99.74 %) | 5,985 / 2,184 / 2 | 1,077 (13.15 %) | 5 (0.06 %) | 3 | 0 / 0 / 629 / 7,563 | 0 | other 5 |
| s0/replay-r5 | 8,170 (99.73 %) | 6,239 / 1,931 / 0 | 1,615 (19.71 %) | 3 (0.04 %) | 1 | 0 / 0 / 1,570 / 6,622 | 0 | other 3 |
| s1/stage1 | 7,994 (97.58 %) | 7,952 / 42 / 0 | 522 (6.37 %) | 36 (0.44 %) | 5 | 0 / 0 / 1,610 / 6,582 | 0 | other 36 |
| s1/expert-r5 | 7,763 (94.76 %) | 7,187 / 457 / 119 | 492 (6.01 %) | 54 (0.66 %) | 11 | 1 / 1 / 1,673 / 6,517 | 0 | other 53, opposite 1 |
| s1/replay-r5 | 6,454 (78.78 %) | 6,027 / 387 / 40 | 395 (4.82 %) | 4 (0.05 %) | 2 | 0 / 0 / 1,251 / 6,941 | 0 | other 4 |
| s2/stage1 | 7,958 (97.14 %) | 6,826 / 1,102 / 30 | 1,182 (14.43 %) | 11 (0.13 %) | 4 | 1 / 1 / 1,452 / 6,738 | 0 | other 11 |
| s2/expert-r5 | 8,161 (99.62 %) | 6,882 / 1,263 / 16 | 1,847 (22.55 %) | 48 (0.59 %) | 10 | 64 / 65 / 1,259 / 6,804 | 0 | other 31, opposite 9, useful 8 |
| s2/replay-r5 | 8,163 (99.65 %) | 7,163 / 991 / 9 | 1,906 (23.27 %) | 100 (1.22 %) | 11 | 130 / 179 / 599 / 7,284 | 0 | opposite 44, other 35, useful 21 |
| total | 70,814 (96.05 %) | 60,486 / 10,103 / 225 | 9,875 (13.39 %) | 262 (0.36 %) | 48 (of 2,304) | 196 / 247 / 10,748 / 62,537 | 0 | |

"Inference" in the third column is a first action that is not a premise copy (all 225 are `( fun … => by` openers the environment accepted). The 262 accepted proofs are all alternative routes (case analysis on the disjunctive common fact); none applies an implication to the result of another, so the primary outcome is 0 of 73,728 in every cell.

### Arm means (mean over 64 groups, then over 3 seeds; 24,576 attempts per arm)

| Arm | First useful | First opposite | First other | First none | First action accepted | Finished | Solve rate | pass@32 | Intended chain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stage1 | 0.004 % (1) | 0.008 % (2) | 15.33 % (3,767) | 84.66 % (20,806) | 97.38 % (23,932) | 10.35 % (2,543) | 0.195 % (48) | 1.30 % (10 of 768 prompts) | 0 |
| expert-r5 | 0.264 % (65) | 0.269 % (66) | 14.49 % (3,561) | 84.98 % (20,884) | 98.04 % (24,095) | 13.90 % (3,416) | 0.435 % (107) | 3.12 % (24 of 768) | 0 |
| replay-r5 | 0.529 % (130) | 0.728 % (179) | 13.92 % (3,420) | 84.83 % (20,847) | 92.72 % (22,787) | 15.93 % (3,916) | 0.435 % (107) | 1.82 % (14 of 768) | 0 |

Two-candidate scores (recounted from `choices.jsonl`): mean q 0.4965 / 0.5027 / 0.4996 for stage1 / expert / replay; `all_four` 0 in every cell.

### Paired contrasts (percentage points; 95 % intervals from 5,000 group resamples)

| Contrast | Metric | s0 | s1 | s2 | 3-seed mean | CI, executor's draws (rng 3701) | CI, own draws (rng 20261130) | Positive on all seeds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| expert − replay | intended chain | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | no |
| expert − replay | solve | +0.024 | +0.610 | −0.635 | 0.000 | [−0.435, +0.431] | [−0.423, +0.444] | no |
| expert − replay | pass@32 | +0.781 | +3.516 | −0.391 | +1.302 | [−0.260, +2.995] | [−0.260, +2.995] | no |
| expert − replay | first useful | 0.000 | +0.012 | −0.806 | −0.264 | [−0.716, +0.045] | [−0.728, +0.057] | no |
| expert − replay | first opposite | 0.000 | +0.012 | −1.392 | −0.460 | [−1.001, −0.061] | [−1.009, −0.057] | no |
| expert − replay | first other | −11.487 | +5.151 | +8.057 | +0.574 | [−2.588, +3.996] | [−2.572, +3.988] | no |
| expert − replay | first action accepted | +0.012 | +15.979 | −0.024 | +5.322 | [+3.019, +7.963] | [+3.035, +7.809] | no |
| expert − stage1 | intended chain | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | no |
| expert − stage1 | solve | +0.049 | +0.220 | +0.452 | +0.240 | [−0.004, +0.549] | [−0.004, +0.553] | yes |
| expert − stage1 | pass@32 | +0.781 | +2.344 | +2.344 | +1.823 | [+0.651, +3.255] | [+0.651, +3.125] | yes |
| expert − stage1 | first useful | 0.000 | +0.012 | +0.769 | +0.260 | [+0.024, +0.570] | [+0.020, +0.545] | no |
| expert − stage1 | first opposite | −0.012 | +0.012 | +0.781 | +0.260 | [+0.057, +0.533] | [+0.049, +0.513] | no |
| replay − stage1 | intended chain | 0 | 0 | 0 | 0 | [0, 0] | [0, 0] | no |
| replay − stage1 | solve | +0.024 | −0.391 | +1.086 | +0.240 | [−0.171, +0.732] | [−0.187, +0.732] | no |
| replay − stage1 | pass@32 | 0.000 | −1.172 | +2.734 | +0.521 | [−0.781, +1.953] | [−0.781, +1.823] | no |
| replay − stage1 | first useful | 0.000 | 0.000 | +1.575 | +0.525 | [+0.106, +1.164] | [+0.098, +1.164] | no |
| replay − stage1 | first opposite | −0.012 | 0.000 | +2.173 | +0.720 | [+0.207, +1.428] | [+0.191, +1.432] | no |
| replay − stage1 | first action accepted | +2.319 | −18.799 | +2.502 | −4.659 | [−7.784, −1.876] | [−7.617, −1.831] | no |

Untouched 24 groups: the intended-chain rate is 0 in every cell, so all three contrasts are 0 with [0, 0] intervals under both sets of draws. Zero-to-half counts (Stage 1 solves 0 of 32, round 5 at least 16 of 32): expert 0 / 0 / 0, replay 0 / 0 / 2 prompts (seeds 0 / 1 / 2), none for chains.

My own draws move no interval end by more than 0.54 points (largest: first-action acceptance, expert − replay, seed 1) and change no interval's relation to zero.

### Strict order (`cc-r5-1`) → any order, per cell (counts of 8,192)

| Cell | First action accepted | Finished | Lean accepted | Intended chain | First useful / opposite / other |
| --- | ---: | ---: | ---: | ---: | ---: |
| s0/stage1 | 7,469 → 7,980 | 732 → 839 | 2 → 1 | 0 → 0 | 0/0/730 → 0/1/705 |
| s0/expert-r5 | 1,239 → 8,171 | 334 → 1,077 | 0 → 5 | 0 → 0 | 0/0/40 → 0/0/629 |
| s0/replay-r5 | 5,344 → 8,170 | 1,101 → 1,615 | 0 → 3 | 0 → 0 | 0/0/1,492 → 0/0/1,570 |
| s1/stage1 | 0 → 7,994 | 0 → 522 | 0 → 36 | 0 → 0 | 0/0/0 → 0/0/1,610 |
| s1/expert-r5 | 138 → 7,763 | 9 → 492 | 0 → 54 | 0 → 0 | 0/0/120 → 1/1/1,673 |
| s1/replay-r5 | 196 → 6,454 | 15 → 395 | 4 → 4 | 0 → 0 | 0/0/88 → 0/0/1,251 |
| s2/stage1 | 7,655 → 7,958 | 1,108 → 1,182 | 11 → 11 | 0 → 0 | 4/5/1,445 → 1/1/1,452 |
| s2/expert-r5 | 5,851 → 8,161 | 689 → 1,847 | 8 → 48 | 0 → 0 | 0/0/765 → 64/65/1,259 |
| s2/replay-r5 | 7,441 → 8,163 | 380 → 1,906 | 0 → 100 | 0 → 0 | 0/0/185 → 130/179/599 |
| total | 35,333 → 70,814 | 4,368 → 9,875 | 25 → 262 | 0 → 0 | 4/5/4,865 → 196/247/10,748 |

The parent run's labels were recomputed with the same code (its premises are declared in order, so `declared` is derived from the text); they agree with the executor's parent labels on all 73,728 attempts.

### Lean reproducibility

456 theorems re-checked in 4.5 s: the 200 random finished attempts (194 rejected, 6 accepted on record) and all 262 accepted attempts; 456 of 456 agree with the recorded verdicts. The laptop binary is the arm64 build of the same Lean release and commit as the pod's x86-64 build.

### Agreement with the executor

| Compared | Quantities | Agree | Disagree | Largest absolute difference |
| --- | ---: | ---: | ---: | ---: |
| `summary.json` → `checkpoints[cell]` (17 metrics × 9 cells) | 153 | 153 | 0 | 1.1 × 10⁻¹⁶ |
| `summary.json` → `arm_means` (mean and ci95, 17 metrics × 3 arms) | 102 | 102 | 0 | 1.1 × 10⁻¹⁶ |
| `summary.json` → `contrasts` (per-seed, mean, ci95; 17 metrics × 3 contrasts) | 153 | 153 | 0 | < 10⁻¹⁵ |
| `summary.json` → `zero_to_half`, `n_groups`, `k`, `bootstrap_draws` | 21 | 21 | 0 | 0 |
| `comparison.json` → `per_cell` (16 fields × 9 cells) | 144 | 144 | 0 | 0 |
| `comparison.json` → `untouched_intended_chain_contrasts`, `untouched_groups` | 10 | 10 | 0 | 0 |
| `comparison.json` → `per_prompt` (2,304 rows × 16 count fields) | 36,864 | 36,864 | 0 | 0 |
| `groups.jsonl` (9 files × 256 problems: 16 count fields plus q, logp, useful_index) | 2,304 rows | all | 0 | 0 |
| per-attempt labels, this run (`first_choice`, `intended_chain`, `first_action_ok`, `declared`) | 73,728 | 73,728 | 0 | — |
| per-attempt labels, parent run (`first_choice`, `intended_chain`) | 73,728 | 73,728 | 0 | — |

`results.md`, read last: the headline counts (70,814 / 9,875 / 262 / 0), the strict → any table, the arm-mean and contrast tables, the zero-to-half counts, the end states (syntax 63,836, done 9,875, truncated 16, step_cap 1), the failure reasons (unbound 33,442, Or.elim on non-or 11,181, binder mismatch 8,184, term 2,755, box on non-arrow 1,735, no semicolon 1,470, malformed 1,339), the declarations before the first inference (none 3,139, one 62,149, two 8,438, three 2) and the first declared premise (h3 35,546, h1 35,036, h2 7) all reproduce exactly. The "95–100 %" range for first-action acceptance is 94.8–99.7 % unrounded, with seed 1's replay at 78.8 % as stated.

## Discrepancies and corrections

1. **First-action acceptance is syntactic (correction to the text of `results.md`).** The relaxed environment accepts `have n : F := hK ;` whenever F is a well-formed formula, without checking that F is premise K's formula. 10,103 of the 70,814 accepted first actions (14.3 %; 13.7 % of all attempts) are such mistyped copies, which Lean rejects: 2,890 in the stage1 arm, 3,904 in the expert arm, 3,309 in the replay arm; per expert checkpoint 2,184 / 457 / 1,263 (seeds 0 / 1 / 2). `results.md` reports "the first action was accepted in 95–100 % of attempts" and ticks the registered "at least 90 % of first actions pass" (99.7 %, 94.8 %, 99.6 %) without saying this. Under the environment's acceptance those numbers are right; if a passing first action has to be a correctly restated premise, the expert checkpoints are at 73.1 %, 87.7 % and 84.0 % (arms: stage1 85.5 %, expert 81.6 %, replay 79.1 %), below the registered line on every seed. The write-up should state both readings and the counts; the "whatever formula sits there" aside in the headline is not enough. No number in `summary.json` or `comparison.json` changes.
2. **Definition behind "38.4 % … chance 40 %".** The figure is the share of attempts whose first declared premise is the useful first application's function premise or its argument premise (28,323 of 73,728 = 38.4 %). The argument premise is the common fact that both branches apply, so it does not distinguish the branches; the two premises exclusive to the useful branch (its function and exit premises) give 28,045 (38.0 %, chance 40 %). Either way there is no preference; the sentence should say which two premises it counts.
3. **Seed heterogeneity worth stating.** Nearly all useful and opposite first inferences come from seed 2 (expert 64 + 65 of 65 + 66; replay 130 + 179 of 130 + 179); seeds 0 and 1 contribute at most one each. The first-action-acceptance contrast expert − replay, +5.3 points with an interval clear of zero, comes entirely from seed 1 (+16.0; seeds 0 and 2 ±0.02): the paired interval is over groups conditional on the seeds and does not express seed-to-seed variation. `results.md` does not report that contrast, so nothing to correct, but the arm-level "first useful" and "first opposite" means should not be read as three-seed effects.
4. **Bootstrap draws.** Using my own generator instead of `default_rng(3701)` changes interval ends by at most 0.54 points and no interval's relation to zero; the executor's intervals reproduce exactly with the executor's draws.
5. **Minor.** The parent run's `attempts.lean.json` files carry no `literal_text` flag (this run's carry `true`); I used the parent's verdicts as recorded and did not re-judge them. The 16 truncated actions (256-token limit) have no `ok` field; I treat them as rejected, and the executor's `first_action_ok` is `False` for the seven of them that are first actions (all in s1/replay-r5), so the two agree.

No disagreement was found in any count, label, interval or hash. The per-attempt disagreement lists in `recount.json` (`agreement.per_attempt_labels.by_kind`, `agreement.parent_per_attempt_labels.by_kind`, `agreement.per_prompt.disagreements`, `agreement.groups_jsonl.disagreements`) are empty.

## What I could not check

- The checkpoint weights: the seals' and manifest's checkpoint hashes agree with each other, but the `.pt` files are not on this laptop, so I did not hash them; likewise the 207 bundle entries (fork, checkpoints) not present locally.
- The environment rule itself (that the pod's `chain_choice_anyorder.py` implements exactly "each premise at most once, at top level, before the first inference"): I did not read the evaluator, by design. What I can say is that every recorded step is consistent with that rule (no finished attempt declares a premise twice, inside a branch or after an inference), the environment's failure reasons include `repeated premise` (1,220), `PR position` (85) and `PR form` (51), and it does not check the copied formula (item 1 above).
- The sampler (temperature, seed 1000, batch layout): I cannot verify the sampling itself. What I could check is the claim that attempt k of a prompt drew the name offset it drew in `cc-r5-1`: the recorded `base` agrees between the two runs for all 8,192 attempts of every cell (`recount.json["totals"]["name_offsets_vs_parent"]`, 0 mismatches in 73,728).
- Pod timing, spend, self-termination and the bucket copy; `worker.log` was not read.
- The pinned inverse parser's ND certificates (`nd` field) were not used or checked; my labels come from the Lean text and the recorded actions.

## Verdict

**PASS WITH CORRECTIONS.** The executor's numbers are reproduced exactly from the raw outputs: the primary outcome is 0 accepted intended chains in 73,728 attempts (0 in each of the nine cells, so every contrast on it is 0 with a [0, 0] interval, also on the 24 untouched groups); Lean accepts 262 attempts (0.36 %), all alternative proofs; solve rate 0.195 % / 0.435 % / 0.435 % and pass@32 1.30 % / 3.12 % / 1.82 % for stage1 / expert / replay; expert − replay on solve rate 0.000 points [−0.435, +0.431] with per-seed +0.024 / +0.610 / −0.635; first-action acceptance 97.4 % / 98.0 % / 92.7 %. Before the numbers go into a conclusion, `results.md` must (1) disclose that first-action acceptance is the environment's syntactic acceptance and give the mistyped-copy counts and the correct-copy-only rates, and (2) define the two premises behind the 38.4 % figure. The reading of the pre-registration is otherwise sound: openings improved, chain counts stayed at zero, and the RL comparison has no resolution on this panel.
