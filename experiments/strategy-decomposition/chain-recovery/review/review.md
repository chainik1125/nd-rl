---
written_on: 2026-11-30
written_by: agent:claude (independent reviewer)
session: cr-k12drop-1
verdict: PASS
---

# Independent recount of the chain-recovery panel readouts (session `cr-k12drop-1`)

Reviewer: agent:claude, acting as the independent reviewer for `experiments/strategy-decomposition/chain-recovery` (workstream strategy-decomposition). Files in this folder: `recount.py` (my script, standard library plus numpy for the bootstrap), `recount.json` (every number below, per readout and per problem) and this `review.md`. Nothing outside this folder was modified; no git command, pod, bucket or network was touched.

## Verdict

**PASS.** On all 78 readouts my recount from the raw attempts and the Lean verdicts reproduces the executor's pooled and per-stratum `strategy_rate`, `solve_rate` and `pass_at_k`, the role counts per stratum and every one of the 256 per-problem `strategy_rate` and `solve_rate` values exactly (maximum absolute difference 0.0 pooled, 0.0 per problem, 0 per-problem disagreements out of 19968 comparisons). Every data-integrity check passed on all 78 files, every pulled checkpoint hash matches the hash recorded in the matching summary, and every replay-side `round_<r>.assumed.json` marker corresponds to a holdout round that trained (`mix_rl_records > 0`). Nothing needs correcting in the numbers. Four observations for the write-up (not discrepancies) are in section 8.

## 1. Independence: what I read and when

Before my counts were final I read only: the raw data (`panel_*.jsonl`, `panel_*.jsonl.lean.json`, `config.json`, `gate.json`, `metrics.jsonl`, `ckpts/*.args.json|.upload.json|.exposure.json`, `ladder/*/round_*.json`, the control folder's `control.json`), `artifacts/k12-drop-s0/panel.jsonl`, `experiments/strategy-decomposition/chain-recovery/proposal.md` and `docs/strategy-decomposition/decomposition.md`. I did not open `score.py`, `proof_methods.py`, `panel_report.py`, `run_chain.py`, `summarize_session.py`, any `*.summary.json`, `recovery*.json`, `status.md`, `launch.md` or any `results.md` at any point before the counts were final, and I have still not opened the executor's code. `metrics.jsonl` names the summary files but carries no panel rates; `gate.json` carries the round-0 pooled rates for seed 0 (`full` 0.254638671875, `holdout` 0.118804931640625), which I saw before counting and which my count reproduced.

Timeline (UTC, 2026-11-30): parser written and self-tested, trial on two readouts; full `count` finished and `recount.json` written at **16:18:34** (the counts were final at this point); first `*.summary.json` opened at about 16:19 to learn its field names; `agree` phase written and run at **16:21:23**. The `count` phase was re-run once afterwards (16:23) to add the checkpoint-exposure sidecar check to the provenance block; the `readouts`, `endpoints`, `panel`, `parser_diag_total` and `agreement` sections of the re-run are byte-identical to the 16:18 version.

## 2. Method

### 2.1 Data checks (every file)

For each of the 78 `panel_<arm>_s<seed>_r<round>.jsonl` files I streamed the lines, hashed the bytes, and checked: 32,768 lines; `n_attempts` = 32,768 in the `.lean.json`; `set == "panel"`; every `name` is one of the 256 panel names and its `schema` equals the panel's `stratum` for that name; each name has exactly 128 attempts with `k` = {0, …, 127}; the `thm` index equals the panel line index; the verdict keys are exactly the finished attempts (`end == "done"` with non-empty `text`) and `n_finished` agrees; verdict values are a subset of {accepted, rejected, parsefail}; `src_sha256` equals the sha256 of the `.jsonl`; and the `lean` version string is recorded.

### 2.2 Parsing the Lean text

I wrote a recursive-descent parser for the whitespace-tokenised Lean text (`recount.py`, class `LeanProof`; the grammar is in the module docstring). Each `have nX : F := TERM ;` binds a node in the current scope. The terms are: a bare name (reiteration, or premise reiteration when the name is `hN`); two names `nA nB` (an application); `Or.inl`/`Or.inr`; `⟨ a , b ⟩`; `n.1`/`n.2`; `n.elim`; `Classical.byContradiction ( fun hh => n hh )`; `( fun ( nY : F ) => by BLOCK )`; and `Or.elim n ( fun … => by BLOCK ) ( fun … => by BLOCK )`. Every `fun` block opens a new scope whose binder shadows outer names and whose `have`s are local; this matters because names are reused inside proofs (in a pre-count survey of `holdout_s0_r8` and `full_s0_r8`, 24,596 of the 53,804 finished proofs bind some `nX` twice, through branch binders and inner `have`s). Within a scope a later `have` with the same name shadows the earlier one, as Lean resolves it. The block's own `exact` (or `exact ( n : False )`) is its conclusion.

A two-name line is an **application (Apply)** when the function's formula has `→` as its top-level connective and **negation elimination (Contradiction family)** when it has `¬`; the function formula is taken from its own `have`, its binder, or the panel theorem for a premise `hN`. This follows decomposition.md, where Apply = `IMPE` only and `NEGE` sits in the Contradiction family. Where the two readings could disagree (a function written as `( X → False )`, which Lean accepts as `¬ X`) I counted the case: it happened in 8 accepted proofs out of 1,204,594; in all of them the sampler's own ND certificate also labels the line `IMPE`, and my reading agreed with the certificate on all of them.

### 2.3 Tracing the dependency to the conclusion

Each node keeps its inputs: an application keeps function and argument; a reiteration keeps its source; `Or.inl`, projections, `.elim` and double negation keep their one input; a `fun` block keeps its block's conclusion node (the binder is a leaf); `Or.elim` keeps the disjunction and both branch conclusions. Starting from the top-level `exact`, I take the transitive closure of these inputs; that is the set of lines the conclusion depends on. Lines outside it (including whole unused nested blocks) are ignored. For every application in the closure I resolve its function and its argument through reiterations only (`have nX : F := nY` with `nY` a name; never through `Or.elim`, projections or blocks) and record role **function** if the function resolves to an application and role **argument** if the argument does. The proof qualifies when the role set is non-empty; it is classed `argument only`, `function only`, `both` or `neither`. Premises, binders (case hypotheses, conditional-proof assumptions) and `Or.elim` results are leaves for this purpose, so Cases → Apply or Construct → Apply never counts.

**Example 1 (qualifies, argument role).** `full_s0_r0`, row 406, `panel_fd42029c3b671997`, accepted:

```
have n21 : ( S → R ) := h1 ; have n22 : ( ( S → R ) → ( ( ( Q ∨ P ) ∧ ( Q ∨ R ) ) ∨ P ) ) := h2 ;
have n23 : ( ( ( ( Q ∨ P ) ∧ ( Q ∨ R ) ) ∨ P ) → ( ( ¬ R ) ∨ ( ( S → R ) ∧ P ) ) ) := h3 ;
have n24 : ( ( ( Q ∨ P ) ∧ ( Q ∨ R ) ) ∨ P ) := n22 n21 ; have n25 : ( ( ¬ R ) ∨ ( ( S → R ) ∧ P ) ) := n23 n24 ; exact n25
```

`exact n25` → `n25 := n23 n24` is an application (n23 : `( … → … )`); its argument `n24` resolves to `n24 := n22 n21`, another application, so the citation has role argument and lies on the conclusion path → class `argument only`. The certificate reads `N4 … : IMPE N2 N1 ; N5 … : IMPE N3 N4`.

**Example 2 (does not qualify: written chain in an unused line).** `holdout_s0_r8`, row 5814, `panel_3e0cb73954d005d9`, accepted. The proof derives `n36 : S` by `Or.elim n33 (…) (…)`; inside the first branch a nested `Or.elim` builds `n38` from the chain `have n40 : S := n34 n33 ; have n41 : … := n35 n40` (Apply → Apply, argument role), but that branch concludes with `exact n39` where `n39 := n34 n33`, so `n38` and the chain are unused. The final `n37 := Or.elim n33 ( … Or.inl n39 … ) ( … n39 := n35 n36 … )` consumes `n36`, an `Or.elim` result (Cases → Apply). Role set on the conclusion path: empty → class `neither`; the exposure-style scan of all written lines does see the chain (counted separately as "accepted with written but unused chain", 1036 proofs in total across the 78 readouts). The certificate agrees: its `IMPE N3 N6`/`IMPE N3 N9` lines sit in a box whose `ORE` result `N11` is never cited.

**Example 3 (chain inside a used case branch).** `holdout_s0_r8`, row 287: `have n21 : … := n19 n18 ; have n22 : … := Or.elim n21 ( fun ( n23 : … ) => by have n24 : … := n20 n21 ; exact n24 ) ( fun ( n23 : P ) => by have n24 : … := n20 n21 ; exact n24 ) ; exact n22`. Both branches apply `n20` to `n21`, itself an application; both branch conclusions are inputs of the used `Or.elim` → `argument only`. Note the repeated `n23`/`n24` names in the two branches, which the scoping handles.

### 2.4 Second opinion from the `nd` certificate

Independently of the Lean text I parsed the sampler's `nd` field (`N<k> [|…] formula : RULE refs ; … ; QED`), traced the closure from the last line through the rule references, followed `R` lines, and read the roles of every `IMPE` whose function or argument reference resolves to an `IMPE`. This is only a cross-check of my own text reading; it is never used as a verdict and never changes a count. It agreed with the Lean-text reading on **1,204,594 of 1,204,594 accepted proofs** (0 disagreements, 0 certificates my parser could not read).

### 2.5 Self-test

`recount.py selftest` runs 12 hand-written proofs (forward chain; curried application; chain through a reiteration; chain in an unused line; negation elimination fed by an application; chain inside a used `Or.elim` branch; chain inside a branch that concludes from its hypothesis instead; a binder shadowing an outer application result; conjunction introduction after the chain; both roles at one application; double negation with an ascribed `exact`; same-scope shadowing) plus two certificate cases. All pass.

### 2.6 Rates and endpoints

Per problem: `strategy_rate` = qualifying / 128, `solve_rate` = accepted / 128, `pass_at_k` = 1 if any attempt accepted (k = 128; I did not compute the unbiased pass@k for smaller k). Pooled = mean over the 256 problems; stratum = mean over the 128 problems whose `schema` is `argument only` or `function only`. Endpoints per seed: threshold = 0.8 × the same-seed `full` round-0 pooled `strategy_rate`; crossing = first holdout round r ∈ {0, …, 8} with pooled `strategy_rate` ≥ threshold; gaps and holdout-minus-replay differences as point estimates; and a problem bootstrap (2,000 draws, numpy `default_rng(20261130 + seed)`, 128 problems resampled with replacement within each stratum, the same draw applied to every readout of the seed so trajectories stay paired) giving 95 % percentile intervals for the gaps and the distribution of the crossing round.

## 3. Data checks: results

All 78 files pass every check (`data_checks.all_pass` true for each; see `recount.json → readouts[*].data_checks`). Totals: 2,555,904 attempts, 2,009,144 finished (`end == "done"`), 2,009,144 verdicts covering exactly the finished rows; 1,204,594 accepted, 804,550 rejected, 0 parsefail; every `src_sha256` matches; every file has 256 names × 128 attempts with k = 0…127; zero schema mismatches; Lean version in every file: `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)`.

## 4. Parser coverage and unclassified constructs

Every one of the 1,204,594 accepted proofs parsed completely; **0 unclassified constructs** (class "accepted but unparsed" = 0). Term counts over all accepted proofs: applications (IMPE) 2,586,115, negation eliminations 51,277, premise reiterations 3,613,752, reiterations 124,290, `Or.inl`/`Or.inr` 489,907, `Or.elim` 594,048, `fun` blocks (IMPI/NEGI) 197,420, conjunction introductions 31,084, projections 71,638, `.elim` 7,522, `Classical.byContradiction` 24,564, ascribed `exact ( n : False )` 42,196. Applications whose function is a lambda-bound name (case hypothesis of implication type): 10,733. Two-name lines whose function formula was written `( X → False )` (Lean accepts it as `¬ X`; read as an implication, matching the certificate's `IMPE`): 8. Applications citing a premise `hN` directly without a reiteration: 0. Accepted proofs containing an Apply → Apply citation only in unused lines: 1036. Qualifying attempts in total: 867,423.

## 5. Agreement with the executor's `panel_*.summary.json` (all 78 readouts)

Pooled `strategy_rate`: executor vs recount; stratum rates from the recount (executor identical, see `recount.json → agreement`); max |Δ| over the 256 per-problem `strategy_rate` values; number of per-problem disagreements (strategy or solve rate). `ckpt` = the summary's `checkpoint_sha256` equals the sha256 of the pulled `.pt` that the readout should come from.

| readout | executor pooled | recount pooled | Δ pooled | arg-only stratum | fn-only stratum | solve | pass@128 | max per-problem Δ | problem disagreements | ckpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| full_s0_r0 | 0.254639 | 0.254639 | 0 | 0.4233 | 0.0860 | 0.2898 | 0.8242 | 0 | 0 | yes |
| full_s0_r1 | 0.427277 | 0.427277 | 0 | 0.6167 | 0.2379 | 0.5332 | 0.9336 | 0 | 0 | yes |
| full_s0_r2 | 0.467102 | 0.467102 | 0 | 0.5878 | 0.3464 | 0.6010 | 0.9492 | 0 | 0 | yes |
| full_s0_r3 | 0.486908 | 0.486908 | 0 | 0.6187 | 0.3551 | 0.6342 | 0.9609 | 0 | 0 | yes |
| full_s0_r4 | 0.490295 | 0.490295 | 0 | 0.6364 | 0.3442 | 0.6244 | 0.9453 | 0 | 0 | yes |
| full_s0_r5 | 0.500427 | 0.500427 | 0 | 0.6458 | 0.3550 | 0.6285 | 0.9570 | 0 | 0 | yes |
| full_s0_r6 | 0.515137 | 0.515137 | 0 | 0.6819 | 0.3483 | 0.6364 | 0.9648 | 0 | 0 | yes |
| full_s0_r7 | 0.506134 | 0.506134 | 0 | 0.6733 | 0.3389 | 0.6291 | 0.9414 | 0 | 0 | yes |
| full_s0_r8 | 0.527985 | 0.527985 | 0 | 0.6804 | 0.3756 | 0.6539 | 0.9570 | 0 | 0 | yes |
| holdout_s0_r0 | 0.118805 | 0.118805 | 0 | 0.2023 | 0.0353 | 0.1577 | 0.8789 | 0 | 0 | yes |
| holdout_s0_r1 | 0.228363 | 0.228363 | 0 | 0.3642 | 0.0925 | 0.3470 | 0.9648 | 0 | 0 | yes |
| holdout_s0_r2 | 0.240082 | 0.240082 | 0 | 0.3497 | 0.1305 | 0.3697 | 0.9648 | 0 | 0 | yes |
| holdout_s0_r3 | 0.309784 | 0.309784 | 0 | 0.4095 | 0.2100 | 0.4694 | 0.9766 | 0 | 0 | yes |
| holdout_s0_r4 | 0.304077 | 0.304077 | 0 | 0.4044 | 0.2037 | 0.4556 | 0.9727 | 0 | 0 | yes |
| holdout_s0_r5 | 0.342926 | 0.342926 | 0 | 0.4431 | 0.2427 | 0.4854 | 0.9688 | 0 | 0 | yes |
| holdout_s0_r6 | 0.360046 | 0.360046 | 0 | 0.4343 | 0.2858 | 0.5263 | 0.9844 | 0 | 0 | yes |
| holdout_s0_r7 | 0.368713 | 0.368713 | 0 | 0.4402 | 0.2972 | 0.5149 | 0.9609 | 0 | 0 | yes |
| holdout_s0_r8 | 0.359955 | 0.359955 | 0 | 0.5251 | 0.1948 | 0.5079 | 0.9688 | 0 | 0 | yes |
| replay_s0_r1 | 0.303650 | 0.303650 | 0 | 0.3859 | 0.2214 | 0.4465 | 0.9766 | 0 | 0 | yes |
| replay_s0_r2 | 0.299286 | 0.299286 | 0 | 0.4342 | 0.1644 | 0.4280 | 0.9180 | 0 | 0 | yes |
| replay_s0_r3 | 0.310730 | 0.310730 | 0 | 0.4379 | 0.1835 | 0.4409 | 0.9180 | 0 | 0 | yes |
| replay_s0_r4 | 0.304810 | 0.304810 | 0 | 0.4370 | 0.1726 | 0.4257 | 0.8438 | 0 | 0 | yes |
| replay_s0_r5 | 0.307068 | 0.307068 | 0 | 0.4019 | 0.2123 | 0.4398 | 0.8359 | 0 | 0 | yes |
| replay_s0_r6 | 0.303864 | 0.303864 | 0 | 0.4371 | 0.1707 | 0.4287 | 0.8008 | 0 | 0 | yes |
| replay_s0_r7 | 0.270264 | 0.270264 | 0 | 0.4117 | 0.1288 | 0.3817 | 0.7891 | 0 | 0 | yes |
| replay_s0_r8 | 0.306549 | 0.306549 | 0 | 0.4678 | 0.1453 | 0.4219 | 0.7617 | 0 | 0 | yes |
| full_s1_r0 | 0.203888 | 0.203888 | 0 | 0.2966 | 0.1112 | 0.2364 | 0.9180 | 0 | 0 | yes |
| full_s1_r1 | 0.411713 | 0.411713 | 0 | 0.5880 | 0.2354 | 0.5279 | 0.9570 | 0 | 0 | yes |
| full_s1_r2 | 0.468170 | 0.468170 | 0 | 0.6707 | 0.2657 | 0.5780 | 0.9648 | 0 | 0 | yes |
| full_s1_r3 | 0.461365 | 0.461365 | 0 | 0.6465 | 0.2762 | 0.5864 | 0.9375 | 0 | 0 | yes |
| full_s1_r4 | 0.484894 | 0.484894 | 0 | 0.6542 | 0.3156 | 0.6194 | 0.9727 | 0 | 0 | yes |
| full_s1_r5 | 0.485901 | 0.485901 | 0 | 0.6731 | 0.2987 | 0.6261 | 0.9492 | 0 | 0 | yes |
| full_s1_r6 | 0.525177 | 0.525177 | 0 | 0.7272 | 0.3231 | 0.6615 | 0.9648 | 0 | 0 | yes |
| full_s1_r7 | 0.518280 | 0.518280 | 0 | 0.6941 | 0.3425 | 0.6524 | 0.9688 | 0 | 0 | yes |
| full_s1_r8 | 0.464172 | 0.464172 | 0 | 0.6644 | 0.2640 | 0.6196 | 0.9805 | 0 | 0 | yes |
| holdout_s1_r0 | 0.119537 | 0.119537 | 0 | 0.2143 | 0.0248 | 0.1562 | 0.7500 | 0 | 0 | yes |
| holdout_s1_r1 | 0.249634 | 0.249634 | 0 | 0.3506 | 0.1487 | 0.3731 | 0.8906 | 0 | 0 | yes |
| holdout_s1_r2 | 0.269501 | 0.269501 | 0 | 0.3331 | 0.2059 | 0.4133 | 0.9062 | 0 | 0 | yes |
| holdout_s1_r3 | 0.318359 | 0.318359 | 0 | 0.3984 | 0.2383 | 0.4597 | 0.9062 | 0 | 0 | yes |
| holdout_s1_r4 | 0.304108 | 0.304108 | 0 | 0.3740 | 0.2343 | 0.4554 | 0.9102 | 0 | 0 | yes |
| holdout_s1_r5 | 0.285553 | 0.285553 | 0 | 0.3547 | 0.2164 | 0.4483 | 0.9023 | 0 | 0 | yes |
| holdout_s1_r6 | 0.335541 | 0.335541 | 0 | 0.4277 | 0.2434 | 0.4938 | 0.9219 | 0 | 0 | yes |
| holdout_s1_r7 | 0.332642 | 0.332642 | 0 | 0.4055 | 0.2598 | 0.4919 | 0.9219 | 0 | 0 | yes |
| holdout_s1_r8 | 0.355652 | 0.355652 | 0 | 0.4136 | 0.2977 | 0.5039 | 0.9219 | 0 | 0 | yes |
| replay_s1_r1 | 0.279327 | 0.279327 | 0 | 0.3478 | 0.2108 | 0.4254 | 0.9453 | 0 | 0 | yes |
| replay_s1_r2 | 0.266418 | 0.266418 | 0 | 0.3070 | 0.2258 | 0.4248 | 0.9180 | 0 | 0 | yes |
| replay_s1_r3 | 0.234375 | 0.234375 | 0 | 0.2679 | 0.2008 | 0.3925 | 0.8789 | 0 | 0 | yes |
| replay_s1_r4 | 0.244934 | 0.244934 | 0 | 0.2842 | 0.2057 | 0.3926 | 0.8398 | 0 | 0 | yes |
| replay_s1_r5 | 0.224213 | 0.224213 | 0 | 0.2662 | 0.1823 | 0.3737 | 0.8164 | 0 | 0 | yes |
| replay_s1_r6 | 0.215210 | 0.215210 | 0 | 0.2426 | 0.1878 | 0.3790 | 0.8203 | 0 | 0 | yes |
| replay_s1_r7 | 0.224213 | 0.224213 | 0 | 0.2520 | 0.1964 | 0.3863 | 0.8086 | 0 | 0 | yes |
| replay_s1_r8 | 0.208740 | 0.208740 | 0 | 0.2122 | 0.2053 | 0.3932 | 0.8281 | 0 | 0 | yes |
| full_s2_r0 | 0.360321 | 0.360321 | 0 | 0.6160 | 0.1047 | 0.3875 | 0.8867 | 0 | 0 | yes |
| full_s2_r1 | 0.398468 | 0.398468 | 0 | 0.6151 | 0.1819 | 0.4898 | 0.9062 | 0 | 0 | yes |
| full_s2_r2 | 0.415344 | 0.415344 | 0 | 0.6025 | 0.2281 | 0.5301 | 0.9141 | 0 | 0 | yes |
| full_s2_r3 | 0.464935 | 0.464935 | 0 | 0.6552 | 0.2747 | 0.5832 | 0.9492 | 0 | 0 | yes |
| full_s2_r4 | 0.487885 | 0.487885 | 0 | 0.6537 | 0.3221 | 0.6050 | 0.9648 | 0 | 0 | yes |
| full_s2_r5 | 0.475861 | 0.475861 | 0 | 0.6392 | 0.3126 | 0.6202 | 0.9688 | 0 | 0 | yes |
| full_s2_r6 | 0.501160 | 0.501160 | 0 | 0.6542 | 0.3481 | 0.6329 | 0.9766 | 0 | 0 | yes |
| full_s2_r7 | 0.523804 | 0.523804 | 0 | 0.6551 | 0.3925 | 0.6524 | 0.9766 | 0 | 0 | yes |
| full_s2_r8 | 0.537598 | 0.537598 | 0 | 0.6846 | 0.3906 | 0.6637 | 0.9609 | 0 | 0 | yes |
| holdout_s2_r0 | 0.202698 | 0.202698 | 0 | 0.3366 | 0.0688 | 0.2328 | 0.7539 | 0 | 0 | yes |
| holdout_s2_r1 | 0.243408 | 0.243408 | 0 | 0.3748 | 0.1121 | 0.3549 | 0.8789 | 0 | 0 | yes |
| holdout_s2_r2 | 0.285126 | 0.285126 | 0 | 0.3829 | 0.1874 | 0.4252 | 0.9414 | 0 | 0 | yes |
| holdout_s2_r3 | 0.306702 | 0.306702 | 0 | 0.3889 | 0.2245 | 0.4577 | 0.9492 | 0 | 0 | yes |
| holdout_s2_r4 | 0.344574 | 0.344574 | 0 | 0.4413 | 0.2479 | 0.4884 | 0.9141 | 0 | 0 | yes |
| holdout_s2_r5 | 0.343201 | 0.343201 | 0 | 0.4418 | 0.2446 | 0.5014 | 0.9414 | 0 | 0 | yes |
| holdout_s2_r6 | 0.351349 | 0.351349 | 0 | 0.4208 | 0.2819 | 0.5069 | 0.9609 | 0 | 0 | yes |
| holdout_s2_r7 | 0.360687 | 0.360687 | 0 | 0.4397 | 0.2817 | 0.5131 | 0.9414 | 0 | 0 | yes |
| holdout_s2_r8 | 0.349548 | 0.349548 | 0 | 0.4214 | 0.2776 | 0.5111 | 0.9688 | 0 | 0 | yes |
| replay_s2_r1 | 0.273407 | 0.273407 | 0 | 0.4042 | 0.1426 | 0.4084 | 0.8828 | 0 | 0 | yes |
| replay_s2_r2 | 0.249542 | 0.249542 | 0 | 0.3862 | 0.1129 | 0.3877 | 0.8516 | 0 | 0 | yes |
| replay_s2_r3 | 0.209778 | 0.209778 | 0 | 0.3268 | 0.0927 | 0.3596 | 0.8047 | 0 | 0 | yes |
| replay_s2_r4 | 0.217102 | 0.217102 | 0 | 0.3484 | 0.0858 | 0.3689 | 0.8125 | 0 | 0 | yes |
| replay_s2_r5 | 0.221222 | 0.221222 | 0 | 0.3507 | 0.0917 | 0.3866 | 0.7773 | 0 | 0 | yes |
| replay_s2_r6 | 0.194946 | 0.194946 | 0 | 0.3093 | 0.0806 | 0.3607 | 0.7266 | 0 | 0 | yes |
| replay_s2_r7 | 0.212738 | 0.212738 | 0 | 0.3343 | 0.0912 | 0.3806 | 0.7500 | 0 | 0 | yes |
| replay_s2_r8 | 0.233856 | 0.233856 | 0 | 0.3479 | 0.1198 | 0.4042 | 0.7500 | 0 | 0 | yes |

Also compared and identical on every readout: the per-stratum `solve_rate` and `pass_at_k`, the per-stratum role counts (argument only / function only / both / neither / failed), the per-problem `solve_rate`, `panel_sha256` (5cdf60ecb7be2597), `k` = 128 and the Lean version string. The copies of the round-0 summaries placed in the replay folders are byte-identical to the holdout folders' copies.…

## 6. Role counts per stratum (recount; executor identical)

Columns per reference stratum: argument only / function only / both / neither / failed (failed = not finished + rejected + parsefail). Each stratum has 16,384 attempts per readout.

| readout | arg-stratum: argO | fnO | both | neither | failed | fn-stratum: argO | fnO | both | neither | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_s0_r0 | 6914 | 18 | 3 | 527 | 8922 | 0 | 1409 | 0 | 626 | 14349 |
| full_s0_r1 | 9973 | 117 | 14 | 1665 | 4615 | 0 | 3896 | 1 | 1806 | 10681 |
| full_s0_r2 | 9516 | 98 | 17 | 2031 | 4722 | 0 | 5675 | 0 | 2356 | 8353 |
| full_s0_r3 | 10000 | 107 | 30 | 2152 | 4095 | 0 | 5818 | 0 | 2675 | 7891 |
| full_s0_r4 | 10294 | 107 | 25 | 1867 | 4091 | 0 | 5640 | 0 | 2528 | 8216 |
| full_s0_r5 | 10368 | 163 | 50 | 1869 | 3934 | 0 | 5817 | 0 | 2329 | 8238 |
| full_s0_r6 | 11017 | 136 | 20 | 1690 | 3521 | 0 | 5707 | 0 | 2284 | 8393 |
| full_s0_r7 | 10869 | 140 | 23 | 1588 | 3764 | 0 | 5553 | 0 | 2441 | 8390 |
| full_s0_r8 | 11020 | 98 | 29 | 1479 | 3758 | 0 | 6154 | 0 | 2646 | 7584 |
| holdout_s0_r0 | 3301 | 13 | 0 | 907 | 12163 | 0 | 579 | 0 | 366 | 15439 |
| holdout_s0_r1 | 5945 | 17 | 5 | 2404 | 8013 | 0 | 1516 | 0 | 1483 | 13385 |
| holdout_s0_r2 | 5691 | 36 | 2 | 2449 | 8206 | 0 | 2138 | 0 | 1797 | 12449 |
| holdout_s0_r3 | 6651 | 51 | 8 | 2589 | 7085 | 0 | 3441 | 0 | 2641 | 10302 |
| holdout_s0_r4 | 6572 | 51 | 3 | 2424 | 7334 | 0 | 3338 | 0 | 2541 | 10505 |
| holdout_s0_r5 | 7175 | 78 | 7 | 2239 | 6885 | 0 | 3977 | 0 | 2428 | 9979 |
| holdout_s0_r6 | 7012 | 96 | 8 | 2736 | 6532 | 0 | 4682 | 0 | 2713 | 8989 |
| holdout_s0_r7 | 7127 | 64 | 22 | 2312 | 6859 | 0 | 4869 | 0 | 2477 | 9038 |
| holdout_s0_r8 | 8505 | 63 | 36 | 2340 | 5440 | 0 | 3191 | 0 | 2508 | 10685 |
| replay_s0_r1 | 6283 | 36 | 3 | 3066 | 6996 | 0 | 3628 | 0 | 1614 | 11142 |
| replay_s0_r2 | 7058 | 52 | 4 | 3152 | 6118 | 0 | 2693 | 0 | 1066 | 12625 |
| replay_s0_r3 | 7136 | 39 | 0 | 3273 | 5936 | 0 | 3007 | 0 | 994 | 12383 |
| replay_s0_r4 | 7154 | 5 | 1 | 3000 | 6224 | 0 | 2828 | 0 | 962 | 12594 |
| replay_s0_r5 | 6583 | 1 | 0 | 3380 | 6420 | 0 | 3478 | 0 | 971 | 11935 |
| replay_s0_r6 | 7161 | 0 | 0 | 2995 | 6228 | 0 | 2796 | 0 | 1095 | 12493 |
| replay_s0_r7 | 6744 | 1 | 1 | 2312 | 7326 | 0 | 2110 | 0 | 1338 | 12936 |
| replay_s0_r8 | 7665 | 0 | 0 | 2374 | 6345 | 0 | 2380 | 0 | 1405 | 12599 |
| full_s1_r0 | 4829 | 20 | 10 | 568 | 10957 | 0 | 1822 | 0 | 496 | 14066 |
| full_s1_r1 | 9612 | 9 | 13 | 2047 | 4703 | 0 | 3857 | 0 | 1759 | 10768 |
| full_s1_r2 | 10897 | 37 | 54 | 1670 | 3726 | 0 | 4353 | 0 | 1929 | 10102 |
| full_s1_r3 | 10440 | 59 | 93 | 1896 | 3896 | 0 | 4526 | 0 | 2200 | 9658 |
| full_s1_r4 | 10620 | 28 | 71 | 2044 | 3621 | 0 | 5170 | 0 | 2362 | 8852 |
| full_s1_r5 | 10881 | 56 | 91 | 2042 | 3314 | 0 | 4894 | 0 | 2552 | 8938 |
| full_s1_r6 | 11797 | 44 | 74 | 1658 | 2811 | 0 | 5294 | 0 | 2810 | 8280 |
| full_s1_r7 | 11238 | 48 | 86 | 1690 | 3322 | 0 | 5611 | 0 | 2704 | 8069 |
| full_s1_r8 | 10772 | 45 | 68 | 1700 | 3799 | 0 | 4325 | 0 | 3393 | 8666 |
| holdout_s1_r0 | 3493 | 14 | 4 | 662 | 12211 | 0 | 406 | 0 | 541 | 15437 |
| holdout_s1_r1 | 5699 | 35 | 10 | 2300 | 8340 | 0 | 2436 | 0 | 1745 | 12203 |
| holdout_s1_r2 | 5384 | 63 | 11 | 2672 | 8254 | 0 | 3373 | 0 | 2041 | 10970 |
| holdout_s1_r3 | 6408 | 106 | 14 | 2279 | 7577 | 0 | 3904 | 0 | 2353 | 10127 |
| holdout_s1_r4 | 6026 | 82 | 19 | 2500 | 7757 | 1 | 3836 | 1 | 2458 | 10088 |
| holdout_s1_r5 | 5708 | 91 | 12 | 2507 | 8066 | 0 | 3546 | 0 | 2826 | 10012 |
| holdout_s1_r6 | 6872 | 112 | 23 | 2470 | 6907 | 0 | 3986 | 2 | 2716 | 9680 |
| holdout_s1_r7 | 6541 | 91 | 12 | 2271 | 7469 | 0 | 4256 | 0 | 2947 | 9181 |
| holdout_s1_r8 | 6633 | 117 | 26 | 2120 | 7488 | 0 | 4878 | 0 | 2739 | 8767 |
| replay_s1_r1 | 5632 | 39 | 28 | 3149 | 7536 | 0 | 3454 | 0 | 1637 | 11293 |
| replay_s1_r2 | 4989 | 35 | 6 | 3440 | 7914 | 0 | 3700 | 0 | 1749 | 10935 |
| replay_s1_r3 | 4364 | 20 | 6 | 3527 | 8467 | 0 | 3290 | 0 | 1656 | 11438 |
| replay_s1_r4 | 4641 | 15 | 0 | 3266 | 8462 | 0 | 3370 | 0 | 1572 | 11442 |
| replay_s1_r5 | 4352 | 8 | 1 | 3376 | 8647 | 0 | 2986 | 0 | 1522 | 11876 |
| replay_s1_r6 | 3970 | 4 | 1 | 3664 | 8745 | 0 | 3077 | 0 | 1704 | 11603 |
| replay_s1_r7 | 4113 | 11 | 5 | 3786 | 8469 | 0 | 3218 | 0 | 1526 | 11640 |
| replay_s1_r8 | 3438 | 33 | 5 | 4364 | 8544 | 0 | 3364 | 0 | 1680 | 11340 |
| full_s2_r0 | 10085 | 6 | 1 | 469 | 5823 | 0 | 1715 | 0 | 421 | 14248 |
| full_s2_r1 | 10020 | 48 | 9 | 1527 | 4780 | 0 | 2980 | 0 | 1466 | 11938 |
| full_s2_r2 | 9819 | 35 | 18 | 1754 | 4758 | 0 | 3738 | 0 | 2006 | 10640 |
| full_s2_r3 | 10697 | 25 | 12 | 1559 | 4091 | 1 | 4500 | 0 | 2315 | 9568 |
| full_s2_r4 | 10673 | 17 | 20 | 1595 | 4079 | 0 | 5277 | 0 | 2244 | 8863 |
| full_s2_r5 | 10402 | 43 | 27 | 1855 | 4057 | 0 | 5121 | 0 | 2874 | 8389 |
| full_s2_r6 | 10658 | 21 | 40 | 1532 | 4133 | 0 | 5703 | 0 | 2785 | 7896 |
| full_s2_r7 | 10671 | 28 | 34 | 1697 | 3954 | 0 | 6430 | 1 | 2517 | 7436 |
| full_s2_r8 | 11173 | 21 | 23 | 1544 | 3623 | 1 | 6398 | 0 | 2589 | 7396 |
| holdout_s2_r0 | 5507 | 4 | 4 | 475 | 10394 | 0 | 1127 | 0 | 510 | 14747 |
| holdout_s2_r1 | 6091 | 33 | 16 | 2414 | 7830 | 0 | 1836 | 0 | 1239 | 13309 |
| holdout_s2_r2 | 6192 | 49 | 32 | 2639 | 7472 | 0 | 3070 | 0 | 1951 | 11363 |
| holdout_s2_r3 | 6289 | 56 | 27 | 2830 | 7182 | 0 | 3678 | 0 | 2117 | 10589 |
| holdout_s2_r4 | 7123 | 88 | 19 | 2877 | 6277 | 0 | 4061 | 0 | 1836 | 10487 |
| holdout_s2_r5 | 7138 | 75 | 26 | 2796 | 6349 | 0 | 4007 | 0 | 2388 | 9989 |
| holdout_s2_r6 | 6804 | 71 | 19 | 2861 | 6629 | 0 | 4619 | 0 | 2236 | 9529 |
| holdout_s2_r7 | 7088 | 94 | 22 | 2813 | 6367 | 0 | 4615 | 0 | 2181 | 9588 |
| holdout_s2_r8 | 6821 | 63 | 21 | 2923 | 6556 | 0 | 4549 | 0 | 2371 | 9464 |
| replay_s2_r1 | 6593 | 16 | 14 | 2960 | 6801 | 0 | 2336 | 0 | 1464 | 12584 |
| replay_s2_r2 | 6298 | 17 | 13 | 3212 | 6844 | 0 | 1849 | 0 | 1314 | 13221 |
| replay_s2_r3 | 5341 | 7 | 7 | 3435 | 7594 | 0 | 1519 | 0 | 1476 | 13389 |
| replay_s2_r4 | 5693 | 6 | 9 | 3576 | 7100 | 0 | 1406 | 0 | 1399 | 13579 |
| replay_s2_r5 | 5722 | 8 | 16 | 3949 | 6689 | 0 | 1503 | 0 | 1470 | 13411 |
| replay_s2_r6 | 5060 | 1 | 7 | 4089 | 7227 | 0 | 1320 | 0 | 1343 | 13721 |
| replay_s2_r7 | 5459 | 10 | 8 | 4035 | 6872 | 0 | 1494 | 0 | 1465 | 13425 |
| replay_s2_r8 | 5658 | 14 | 28 | 4235 | 6449 | 0 | 1963 | 0 | 1348 | 13073 |

## 7. Registered endpoints (recount)

Pooled `strategy_rate` by round (256 problems × 128 attempts each; 3 seeds):

| seed | arm | r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | full | 0.2546 | 0.4273 | 0.4671 | 0.4869 | 0.4903 | 0.5004 | 0.5151 | 0.5061 | 0.5280 |
| 0 | holdout | 0.1188 | 0.2284 | 0.2401 | 0.3098 | 0.3041 | 0.3429 | 0.3600 | 0.3687 | 0.3600 |
| 0 | replay | — | 0.3036 | 0.2993 | 0.3107 | 0.3048 | 0.3071 | 0.3039 | 0.2703 | 0.3065 |
| 1 | full | 0.2039 | 0.4117 | 0.4682 | 0.4614 | 0.4849 | 0.4859 | 0.5252 | 0.5183 | 0.4642 |
| 1 | holdout | 0.1195 | 0.2496 | 0.2695 | 0.3184 | 0.3041 | 0.2856 | 0.3355 | 0.3326 | 0.3557 |
| 1 | replay | — | 0.2793 | 0.2664 | 0.2344 | 0.2449 | 0.2242 | 0.2152 | 0.2242 | 0.2087 |
| 2 | full | 0.3603 | 0.3985 | 0.4153 | 0.4649 | 0.4879 | 0.4759 | 0.5012 | 0.5238 | 0.5376 |
| 2 | holdout | 0.2027 | 0.2434 | 0.2851 | 0.3067 | 0.3446 | 0.3432 | 0.3513 | 0.3607 | 0.3495 |
| 2 | replay | — | 0.2734 | 0.2495 | 0.2098 | 0.2171 | 0.2212 | 0.1949 | 0.2127 | 0.2339 |

| seed | full r0 (baseline) | threshold 0.8×baseline | baseline < 0.10? | first holdout round ≥ threshold | cumulative training rollouts at crossing | holdout rounds ≥ threshold | persists to r8 | gap full−holdout r0 | gap at crossing | gap r8 | holdout−replay r1 | holdout−replay r8 | replay alone ≥ threshold |
|---|---:|---:|:--:|---:|---:|---|:--:|---:|---:|---:|---:|---:|---|
| 0 | 0.2546 | 0.2037 | no | 1 | 143,840 | 1,2,3,4,5,6,7,8 | yes | +0.1358 | +0.1989 | +0.1680 | -0.0753 | +0.0534 | first at round 1 |
| 1 | 0.2039 | 0.1631 | no | 1 | 143,840 | 1,2,3,4,5,6,7,8 | yes | +0.0844 | +0.1621 | +0.1085 | -0.0297 | +0.1469 | first at round 1 |
| 2 | 0.3603 | 0.2883 | no | 3 | 431,520 | 3,4,5,6,7,8 | yes | +0.1576 | +0.1582 | +0.1880 | -0.0300 | +0.1157 | never (rounds 1–8) |

Training rollouts: 143,840 attempted rollouts per holdout round (4,495 prompts × 32), from the summaries' `training_rollouts`; the replay-only arm records 0.

Problem bootstrap (2,000 draws, paired across checkpoints, resampling problems within each stratum), 95 % percentile intervals:

| seed | gap full−holdout r0 | gap full−holdout r8 | holdout−replay r1 | holdout−replay r8 | first holdout crossing round (draws) | first replay crossing round (draws) |
|---|---|---|---|---|---|---|
| 0 | +0.1361 [+0.1143, +0.1588] | +0.1679 [+0.1330, +0.2055] | -0.0759 [-0.0996, -0.0524] | +0.0523 [+0.0124, +0.0906] | 1: 1961, 2: 38, 3: 1 | 1: 2000 |
| 1 | +0.0843 [+0.0633, +0.1048] | +0.1081 [+0.0793, +0.1358] | -0.0298 [-0.0485, -0.0103] | +0.1473 [+0.1124, +0.1830] | 1: 2000 | 1: 2000 |
| 2 | +0.1576 [+0.1366, +0.1781] | +0.1880 [+0.1587, +0.2182] | -0.0297 [-0.0464, -0.0135] | +0.1165 [+0.0825, +0.1511] | 2: 786, 3: 1085, 4: 129 | 1: 234, 8: 1, never: 1765 |

## 8. Observations for the write-up (not discrepancies)

1. **The replay-only arm reaches the registered threshold without any rollouts in two of three seeds.** At round 1 the replay-only pooled rate exceeds the holdout rate in every seed (holdout − replay = -0.0753 / -0.0297 / -0.0300 for seeds 0 / 1 / 2, all three bootstrap intervals below zero), and for seeds 0 and 1 the replay-only arm alone is at or above 0.8 × full-r0 from round 1 on (seed 2 never). The round-1 crossings for seeds 0 and 1 therefore cannot be attributed to verifier-selected discoveries; only seed 2 (crossing at round 3, bootstrap draws 2: 786, 3: 1085, 4: 129) separates the two arms on the registered endpoint, and by round 8 holdout exceeds replay in all seeds (+0.0534 / +0.1469 / +0.1157, intervals above zero). The write-up should state the replay-only crossings next to the holdout crossings.
2. **Fine-tuning seeds differ between arms.** The `.args.json` sidecars show the holdout rounds fine-tuned with `--seed` 1…8 (seed 0), 1001…1008 (seed 1), 2001…2008 (seed 2), while every replay-only round used `--seed` 0 / 1 / 2 respectively (and the same 20,000 frozen rows, as registered). Same `--steps 600`, `--lr 3e-4`, `--recs 128` and init chain. This is a protocol asymmetry to document, not a counting matter.
3. **RL-round `.args.json` record `n_layer: 4, d: 256`** (the trainer's defaults) although the checkpoints are the 6-layer, width-384 model continued from `--init`. Presumably the architecture comes from the loaded checkpoint; the executor should confirm this in one line.
4. The 8 accepted proofs that write `( X → False )` as a formula are read as applications here and as `IMPE` by the sampler's certificate; two of them carry a qualifying role (`holdout_s0_r2` row 5369 argument; `holdout_s2_r8` row 27475 function, the latter from a different line). The executor's per-problem numbers agree with mine on both, so the executor's scorer treats them the same way.

## 9. Provenance

* **Checkpoint hashes.** 81 `.pt` files hashed (sha256 and md5): 27 holdout-side (`stage1_holdout_s*` + `cr_T1_holdout_s*_r1..8`), 27 replay-side (`stage1_holdout_s*` copy + `cr_T1_replay_s*_r1..8`), 27 control (`stage1_best12_s*_b1200`, `la_T1_best12_s*_r1..8`). The md5 in each `.upload.json` sidecar matches (54/54). The control sha256 values match `control.json` and each seed's `config.json` (54/54). The `stage1_holdout_s<seed>.pt` copies in the holdout and replay folders are identical for all three seeds. **Every readout's `checkpoint_sha256` in the executor's summary equals the sha256 of the corresponding pulled `.pt`: 78/78** (full r0 → `stage1_best12_s<seed>_b1200.pt`, full r → `la_T1_best12_s<seed>_r<r>.pt`, holdout r0 → `stage1_holdout_s<seed>.pt`, holdout r → `cr_T1_holdout_s<seed>_r<r>.pt`, replay r → `cr_T1_replay_s<seed>_r<r>.pt`; the summary's `checkpoint` basename also matches in every case).
* **Ladder markers.** Each replay folder holds real copies of the holdout's `round_<r>.json` for the rounds that had finished when the replay pod started (7 files: s0 r1–2, s1 r1–2, s2 r1–3; all byte-identical to the holdout folders' records) and `round_<r>.assumed.json` markers for the rest (17 markers: s0 r3–8, s1 r3–8, s2 r4–8). **Every marker corresponds to a holdout `round_<r>.json` with `mix_rl_records > 0`** (seed 0: 45012, 61056, 66164, 68176, 69076, 69628, 69944, 70068; seed 1: 43096, 59000, 65428, 67864, 68940, 69492, 69792, 70004; seed 2: 43488, 59532, 65148, 67712, 68720, 69304, 69652, 69840), so the "assume trained" step was correct in every round and the replay arm did not skip a round it should have skipped.
* **Init chains.** From the `.args.json` sidecars, `cr_T1_holdout_s<seed>_r<r>` was initialised from `_r<r-1>` (r1 from `stage1_holdout_s<seed>.pt`) on `mix_<r>.jsonl`, and `cr_T1_replay_s<seed>_r<r>` from `cr_T1_replay_s<seed>_r<r-1>` (r1 from the stage-1 copy) on `replay_s<seed>.jsonl`, 600 updates each: all 48 links check out.
* **Clean replay.** The `.exposure.json` sidecars of all 24 replay-only checkpoints and the 3 (+3 copied) stage-1 holdout checkpoints record `training_rows_with_written_chain = 0` and `chain_consumer_presentations = 0`; the holdout RL rounds record 196–1,128 self-discovered chain rows per round, which the protocol allows.
* **Not checked.** I did not re-run Lean (the `.lean.json` verdicts are taken as given), did not verify the paired evaluation seeds, did not open the `.pt` files beyond hashing, did not audit the RL training mixes for leakage beyond the sidecar counters, and did not compute pass@k for k < 128.

## 10. Files

* `recount.py` — the script; `selftest`, `count` and `agree` subcommands; commands used are in its docstring.
* `recount.json` — per readout: data checks, parser diagnostics, rates (pooled and per stratum), role counts, per-problem strategy and accepted counts/rates; per seed: endpoints and bootstrap; provenance (all hashes, sidecar fields, markers, init chains); agreement (per readout, per metric, per problem).
* `review.md` — this file.

Verdict line: **PASS** — executor's panel readouts reproduced exactly on all 78 readouts and 19,968 per-problem values; provenance and markers consistent; no corrections required.
