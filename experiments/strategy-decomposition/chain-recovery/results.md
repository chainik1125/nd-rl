---
written_on: 2026-11-30
written_by: agent:claude
---

# How many RL rollouts recover Apply → Apply? Results of `cr-k12drop-1`

**Status: closed. Run complete 2026-11-30T09:18Z on all three seeds; independent reviewer recount verdict PASS** (`review/review.md`, `review/recount.py`, `review/recount.json`: a separate Lean-text parser, written before the reviewer opened any scoring code or summary, reproduced every pooled, per-stratum and per-problem value of all 78 readouts exactly, 0 disagreements on 19,968 per-problem values, with every checkpoint hash and every assumed-round marker consistent). Every number here is therefore both the executor's count from `panel_report.py` and the reviewer's. Pre-registration: `proposal.md` as revised 2026-11-29 (drop design, Dan's control, k = 128, replay-only arm) and registered in commit `9ed2309b` before any run; the batch-size and parallel-pod changes made during the run are operational (`status.md`, `questions.md`) and do not touch the registered measures.

## What ran

Three seeds (0, 1, 2), one holdout Stage-1 per seed trained from scratch on K12 minus the 2,915 proofs with a written Apply → Apply chain (152,085 rows; `holdout_k12.jsonl.gz`, sha256 `d89bc6bf…`), with Dan's cap-12 best-state recipe and `--best_steps` equal to his realised step counts (23,951 / 23,987 / 24,123). The exposure accounting of every Stage-1 run presented zero chain-consumer steps and zero chain rows (`ckpts/stage1_holdout_s{0,1,2}.pt.exposure.json`). Three arms per seed:

- **control**: Dan's existing full-K12 model, his Stage-1 checkpoint and eight T1 ladder checkpoints (`stage1_best12_s{s}_b1200.pt`, `la_T1_best12_s{s}_r1..8.pt`), read on the panel, never retrained.
- **holdout + RL**: Dan's T1 verifier-guided expert iteration on the holdout Stage-1 for eight rounds (4,495 prompt-only targets, 32 attempts each at T 0.8, 143,840 attempted rollouts per round, 600 fine-tuning updates per round on up to 20,000 frozen clean replay rows plus the round's Lean-accepted proofs, 65,000–70,000 training records per round).
- **holdout + replay only**: eight fine-tuning calls of 600 updates on the same frozen 20,000 clean rows from the same Stage-1 checkpoint, no rollouts (same optimiser settings as the RL arm's fine-tune: lr 3e-4 to 3e-5, warm-up 50, 128 records per step; the only differences in `.args.json` are the data file and the data-order seed).

Readout: 256 fresh panel problems (128 "argument only" and 128 "function only" reference skeletons, class-disjoint from K12, the RL targets and all evaluation sets), 128 attempts per problem at T 1.0, Lean 4.36.0 as the only judge, 32,768 attempts per checkpoint; 78 readouts in all (per seed: control rounds 0–8, holdout rounds 0–8, replay rounds 1–8). The gate passed on every seed (holdout round 0 between 0 and 80 % of the paired control round 0; `gate.json`).

Compute history (all pods self-terminated; details in `status.md`): the first launch on A40 pods died of CUDA out-of-memory in the round-1/2 panel readouts at `--batch 2048`; a resume at panel batch 1,024 died again at ladder round 3 (the ladder sampler at Dan's 2,048, 41.6 GB on a 44 GB card); the run then moved to A100 80 GB pods with Dan's ladder batch of 2,048 and a panel batch of 512, and the replay-only arm ran on its own three pods. Rounds 1–2 and parts of round 3 were therefore sampled at other batch sizes than rounds 3–8; per Dan's `state_sample.py` the batch is a sampling re-draw, never a correctness change, and the attempts, seed and temperature were unchanged. The replay pods assumed the holdout round had trained before mirroring it (rounds 3–8 for seeds 0 and 1, rounds 4–8 for seed 2); every assumption is confirmed by the holdout `round_r.json` (`mix_rl_records` 65,428–70,068). Spend: 40.3 pod-hours and **$61.53** by the Runpod console (`docs/strategy-decomposition/spend.md`) against the proposal's $21–27; the overrun is the two out-of-memory restarts and the A100 price.

## Headline (pooled strategy rate, 256 problems × 128 attempts, 3 seeds)

Strategy rate = fraction of attempts that Lean accepts **and** that use an Apply → Apply citation on the path to the conclusion. Intervals are 95 % problem-bootstrap intervals (2,000 draws, resampled within each stratum, paired across checkpoints; `recovery_merged.json` per seed, produced by `summarize_session.py --merged`).

| seed | control r0 | holdout r0 | gap r0 | first crossing (80 % of control r0) | rollouts at crossing | replay-only crosses? | holdout r8 | replay r8 | holdout − replay, r8 | control r8 | gap r8 |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.255 | 0.119 | +0.136 [+0.114, +0.158] | round 1 (1,969 of 2,000 draws) | 143,840 | yes, round 1 | 0.360 | 0.307 | +0.053 [+0.013, +0.093] | 0.528 | +0.168 [+0.133, +0.205] |
| 1 | 0.204 | 0.120 | +0.084 [+0.065, +0.105] | round 1 (2,000 of 2,000) | 143,840 | yes, round 1 | 0.356 | 0.209 | +0.147 [+0.113, +0.182] | 0.464 | +0.109 [+0.081, +0.136] |
| 2 | 0.360 | 0.203 | +0.158 [+0.136, +0.179] | round 3 (1,098 of 2,000; round 2 in 761) | 431,520 | no (max 0.273 < 0.288) | 0.350 | 0.234 | +0.116 [+0.080, +0.152] | 0.538 | +0.188 [+0.159, +0.216] |
| mean | 0.273 | 0.147 | +0.126 | | | | 0.355 | 0.250 | +0.105 | 0.510 | +0.155 |

Three things the table says:

1. **The holdout starts with the strategy, at about half the control's rate.** Dropping every written chain did not remove it: 0.119 / 0.120 / 0.203 at round 0 against 0.255 / 0.204 / 0.360, and the gap excludes zero on every seed. The model composes two applications it has only ever seen separately.
2. **The registered threshold is reached within eight rounds on every seed**, at round 1 for seeds 0 and 1 and round 3 for seed 2. But the replay-only continuation reaches the same threshold at round 1 for seeds 0 and 1 with zero rollouts, so on those seeds the crossing is not evidence for verifier-selected discoveries; seed 2's replay-only arm never crosses, and its RL crossing at round 3 is. At round 1 the RL arm is **below** the replay-only arm on every seed (−0.075 [−0.099, −0.052], −0.030 [−0.050, −0.009], −0.030 [−0.047, −0.015]).
3. **Expert iteration pulls ahead of replay from round 3 (seeds 1, 2) or round 6 (seed 0) and the lead grows to +0.05 to +0.15 at round 8** (all three intervals exclude zero). The gap to the control never closes: at round 8 the holdout sits 0.11–0.19 below Dan's ladder, about the same as at round 0, with the caveat that Dan's own ladder replay contained about 376 chain proofs per round (his replay is drawn from full K12), so his later rounds are not a clean comparison; only round 0 is.

![pooled strategy rate by round and the paired RL-minus-replay difference](figures/strategy_rate_by_round.png)

## Trajectories

Pooled strategy rate (256 problems, 128 attempts, per seed and seed mean; `summarize_session.py cr-k12drop-1`):

| arm | r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7 | r8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control, mean | 0.273 | 0.412 | 0.450 | 0.471 | 0.488 | 0.487 | 0.514 | 0.516 | 0.510 |
| control, s0 / s1 / s2 | .255 / .204 / .360 | .427 / .412 / .398 | .467 / .468 / .415 | .487 / .461 / .465 | .490 / .485 / .488 | .500 / .486 / .476 | .515 / .525 / .501 | .506 / .518 / .524 | .528 / .464 / .538 |
| holdout + RL, mean | 0.147 | 0.240 | 0.265 | 0.312 | 0.318 | 0.324 | 0.349 | 0.354 | 0.355 |
| holdout + RL, s0 / s1 / s2 | .119 / .120 / .203 | .228 / .250 / .243 | .240 / .270 / .285 | .310 / .318 / .307 | .304 / .304 / .345 | .343 / .286 / .343 | .360 / .336 / .351 | .369 / .333 / .361 | .360 / .356 / .350 |
| holdout + replay only, mean | (0.147) | 0.285 | 0.272 | 0.252 | 0.256 | 0.251 | 0.238 | 0.236 | 0.250 |
| holdout + replay only, s0 / s1 / s2 | | .304 / .279 / .273 | .299 / .266 / .250 | .311 / .234 / .210 | .305 / .245 / .217 | .307 / .224 / .221 | .304 / .215 / .195 | .270 / .224 / .213 | .307 / .209 / .234 |

By reference stratum (seed mean; the per-seed values are in the `--strata` output):

| arm | stratum | r0 | r1 | r3 | r5 | r8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| control | argument only | 0.445 | 0.607 | 0.640 | 0.653 | 0.676 |
| control | function only | 0.101 | 0.218 | 0.302 | 0.322 | 0.343 |
| holdout + RL | argument only | 0.251 | 0.363 | 0.399 | 0.413 | 0.453 |
| holdout + RL | function only | 0.043 | 0.118 | 0.224 | 0.235 | 0.257 |
| holdout + replay only | argument only | | 0.379 | 0.344 | 0.340 | 0.343 |
| holdout + replay only | function only | | 0.192 | 0.159 | 0.162 | 0.157 |

The function role (curried application, `(f(x))(y)`) is rare in both arms at round 0 and is where most of the RL arm's late gain over replay comes from: at round 8 the RL arm's function-only rate is 0.195 / 0.298 / 0.278 against the replay arm's 0.145 / 0.205 / 0.120. Accepted proofs essentially never use the role the reference does not (the "both" and cross-role counts are a few dozen of 16,384 per stratum).

Average solve rate and pass@128 (pooled, seed mean):

| arm | solve r0 | solve r1 | solve r8 | pass@128 r0 | pass@128 r1 | pass@128 r8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 0.305 | 0.517 | 0.646 | 0.876 | 0.932 | 0.966 |
| holdout + RL | 0.182 | 0.358 | 0.508 | 0.794 | 0.911 | 0.953 |
| holdout + replay only | (0.182) | 0.427 | 0.406 | (0.794) | 0.935 | 0.780 |

The replay-only arm's solve rate and pass@128 fall from round 2 on (pass@128 0.935 → 0.780): 4,800 further updates on the same 20,000 rows over-fit. The RL arm, which sees fresh accepted rollouts every round, keeps rising.

"New capability" counts, as the house rule asks: problems the round-0 holdout never solved with the chain (0 of 128 attempts) numbered 47 / 79 / 80 of 256; of those, the round-8 RL checkpoint uses the chain on at least half its attempts on 1 / 10 / 5, the round-8 replay-only checkpoint on 2 / 5 / 1 and Dan's round-8 control on 9 / 12 / 20. The recovery is a rise in rate on problems the holdout could already solve sometimes, not a set of newly conquered problems; this write-up makes no "new capability" claim.

## Exposure during RL

The holdout model's own Lean-accepted discoveries are the only chain exposure in the RL arm (the replay rows carry none, by construction and by audit). Rows with a written chain in each round's training mix, per seed, from `metrics.jsonl` (`exposure.training_rows_with_written_chain`; up to four copies of each accepted target proof), and distinct new accepted training proofs using the chain in that round (`new_distinct_qualifying_proofs`):

| round | chain rows in mix, s0 / s1 / s2 | new distinct qualifying proofs, s0 / s1 / s2 | mix size (seed 0) |
| --- | ---: | ---: | ---: |
| 1 | 204 / 212 / 196 | 59 / 68 / 61 | 66,164 at r3 (first restored) |
| 2 | 508 / 548 / 544 | 144 / 204 / 167 | |
| 3 | 684 / 732 / 704 | 193 / 262 / 228 | 66,164 |
| 4 | 780 / 880 / 848 | 249 / 377 / 330 | 68,176 |
| 5 | 908 / 980 / 960 | 377 / 433 / 452 | 69,076 |
| 6 | 936 / 992 / 960 | 409 / 521 / 595 | 69,628 |
| 7 | 920 / 1,096 / 1,024 | 504 / 563 / 695 | 69,944 |
| 8 | 988 / 1,128 / 1,064 | 573 / 640 / 694 | 70,068 |

The first accepted training chain appears in round 1 on every seed (59–68 distinct proofs, 196–212 rows of a 66,000-row mix, 0.3 %); by round 8 chain rows are 1.4–1.6 % of the mix, close to the 1.88 % dose the control had in pretraining. Cumulative accepted training proofs reach 945,859 / 966,795 / 960,021 of 1,150,720 attempts per seed. The mix sizes are 65,428–70,068 records per round, so the 20,000 replay rows are 29–31 % of every round's training data.

## Against the pre-registration

| registered | observed |
| --- | --- |
| Lower strategy-use rate in the holdout arm before RL | Yes: 0.147 vs 0.273 (seed mean), gap excludes zero on all three seeds |
| Recovery to ≥ 80 % of the same-seed control's round-0 rate within eight rounds | Yes on all seeds: round 1, 1, 3 (143,840 / 143,840 / 431,520 attempted rollouts); the crossing persists at every later round |
| Flag a control baseline below 10 % as uninformative | Not triggered (0.204–0.360) |
| Attribute gains to verifier-selected discoveries only against the replay-only continuation | Seeds 0 and 1 cross on replay alone at round 1; seed 2 does not. RL exceeds replay from round 3 (seeds 1, 2) or 6 (seed 0); +0.05 to +0.15 at round 8 |
| Report the full-minus-holdout gap at round 0, at the crossing and at the end | r0: +0.136 / +0.084 / +0.158; at the crossing: +0.199 / +0.162 / +0.158; r8: +0.168 / +0.109 / +0.188; none closes |
| Transfer claim across skeletons | Not made: the panel has one skeleton per role; this is within-skeleton recovery |

## Raw samples

Twenty-four raw attempts were read from the `.jsonl` files with their Lean verdicts and the scorer's role (`read_samples.py` in the session scratchpad; row indices in the list below so they can be reopened):

- Holdout + RL, seed 0, round 8, rows 24, 28, 29 (argument-only problem `panel_fd42029c…`) and rows 16278–16280 (function-only `panel_b500c495…`): every accepted chain proof is the canonical six-step form, three premise reiterations, two applications, `exact`; the function-only ones apply the derived implication to the given antecedent (`have n13 : (Q → S) := n12 n10 ; have n14 : S := n13 n11`).
- Rows 297 and 300 of the same file, Lean-accepted, role "neither": the model derives the intermediate by one application, wraps it in `Or.inr`, then eliminates the disjunction with the second application inside the right branch. The conclusion depends on both applications, but the second cites the case hypothesis, not the first application's result, so under the registered written-citation rule it is Apply → Construct → Cases → Apply and earns no credit. This detour is common in the trained holdout (2,340 "neither" attempts of 16,384 in the argument-only stratum at round 8, against 907 at round 0) and appears in the control as well (1,479 at round 8). A reader who counts semantic rather than written chains would score the holdout higher; the registered measure is the written one and is kept.
- Rows 30 and 133 (Lean-rejected): reiterating the wrong line as the argument (`n19 n20` with `n20 : S → R` against `n19 : (… ∨ P) → …`) and applying `n4 : Q → …` to `n2 : ¬(…)`; both are type errors Lean catches. Row 0 ("syntax"): the generation breaks off mid-formula after three steps.
- Replay-only, seed 1, round 1, rows 16283–16286 (function-only): the same canonical curried form as the trained RL model, with no sign of anything the replay could have shown it. Holdout round 0, seed 1, rows 15937–15938: identical proofs from the untrained holdout, at a lower rate.
- Control, seed 2, round 0 (rows 223, 228), holdout + RL seed 2 round 3 (rows 52, 53, and the "neither" detour at row 204 on `panel_32ef1b24…`), control seed 1 round 8 (rows 14, 15): the same forms throughout.

## Second look at the replay-only jump at round 1

A result that looks surprisingly good gets a scoring-bug and leak check first. Six hundred updates on 20,000 chain-free rows raise the holdout's pooled rate from 0.147 to 0.285 (seed mean), with the function-only stratum going from 0.043 to 0.192. Checks: the readout code, panel, k, temperature and Lean build are identical for every arm; the replay rows are the frozen draws audited to zero written chains and zero encoded state/action overlap with the 2,969 chain-consumer pairs (`proposal.md`, readiness table); the round-1 replay checkpoint has its own sha256 and 600 more updates than the Stage-1 file (`panel_replay_s{s}_r1.summary.json` against `panel_holdout_s{s}_r0.summary.json`); the `.args.json` of the replay fine-tune and of the RL arm's round-1 fine-tune differ only in the data file and data-order seed. The same step raises the control from 0.273 to 0.412 and raises solve rate (0.18 → 0.43) and pass@128 (0.79 → 0.94) in the replay arm, so the jump is a property of the first T1 fine-tuning call on the Stage-1 best-state checkpoint (a general sharpening of the sampled policy that lifts every composition, the rare one included), not a leak of the strategy. The leak check finds nothing; the interpretation is that the holdout model has the strategy latent at round 0 and ordinary fine-tuning elicits more of it. That the RL arm trails replay at round 1 fits: its round-1 mix is 70 % the model's own round-0 proofs, which use the chain in 0.3 % of rows, so the first RL update is pulled toward a policy that uses it less.

## Selection effects and caveats

- The control's T1 ladder is Dan's historical run, whose per-round replay came from full K12 (about 376 chain proofs per round). Round 0 is the clean paired comparison; the control's later rounds are upper-bounded by exposure the holdout never gets. The holdout's own ladder used frozen clean replay (registered).
- Rounds 1–2 (all seeds) and part of round 3 were sampled on A40 pods at panel batch 2,048 or 1,024; the rest at 512 on A100 pods, with the ladder sampler at Dan's 2,048 throughout except the seed-0 round-3 ladder sample, which was restarted from the round-2 checkpoint on the A100 pod. Batch size is a sampling re-draw (`NOISE_FLOOR.md` in Dan's fork), so point estimates are comparable; no number was selected on it.
- The gate (holdout round 0 between 0 and 80 % of the control) passed on every seed; no seed was dropped.
- Five seeds of assumed holdout rounds on the replay pods were all confirmed trained (`round_r.assumed.json` vs `mix_rl_records`, listed by `summarize_session.py`).
- One panel skeleton per role (three premises, two steps). The result is recovery on fresh instances of these two skeletons, not transfer across proof structures.
- Dan's seed-1 round-8 control checkpoint dips (0.518 → 0.464 pooled; 0.342 → 0.264 function-only); it is his checkpoint, read as is.
- 128 attempts at T 1.0 per problem give per-checkpoint pooled standard errors of about 0.01–0.02 over problems; round-to-round wiggles of that size in the trajectories are noise.
- Every strategy decision in the scorer is the registered written-citation rule; the "neither" detour above is the one place where a semantic rule would differ, and it would raise both arms.

## Conclusion

Removing every written Apply → Apply proof from pretraining halves the model's use of the strategy on fresh problems but does not remove it (0.147 vs 0.273 at round 0, three seeds, intervals exclude zero). Eight rounds of Dan's expert iteration with clean replay lift the holdout to 0.355, past 80 % of the control's starting rate on every seed, at 143,840 attempted rollouts (seeds 0 and 1) and 431,520 (seed 2). The first fine-tuning call alone, with no rollouts, produces most of the early rise (0.285 at round 1, more than the RL arm's 0.240) and crosses the threshold on two seeds; verifier-selected discoveries matter from round 3 onwards and are worth +0.05 to +0.15 by round 8 over replay alone, with the function role gaining most. The holdout never catches Dan's ladder, which started higher and whose replay still contained the strategy. Within this skeleton pair, then: the strategy is latent after a pure drop, cheap to elicit, and slow to push further; a transfer claim needs the reserved-skeleton panel the plan names for the next experiment.

## Files

- Raw attempts, Lean sidecars, summaries, checkpoints, ladder round files, metrics and logs: private bucket `hf://buckets/cyu-later/nd-figures/chain-recovery/cr-k12drop-1/{s0,s1,s2,s0-replay,s1-replay,s2-replay}/`, mirrored by `pull.sh cr-k12drop-1` to `~/.cache/nd-rl/chain-recovery/cr-k12drop-1/` (4.4 GB per holdout folder, 1.0 GB per replay folder).
- Tables and figure: `code/.venv/bin/python code/strategy-decomposition/summarize_session.py cr-k12drop-1 --strata --merged --capability --figure experiments/strategy-decomposition/chain-recovery/figures/strategy_rate_by_round.png` (writes `recovery_merged.json` beside each seed's `recovery.json`, whose `holdout_vs_replay` is empty because the replay arm ran on another pod).
- Reviewer recount: `review/recount.py`, `review/recount.json`, `review/review.md`.

**Reviewer recount: PASS** (2026-11-30T16:22Z; agent reviewer, 2,555,904 attempts recounted, 1,204,594 accepted, 867,423 qualifying). Observations the reviewer asked to be recorded, none a discrepancy: the fine-tune data-order seed differs between arms (holdout rounds use seeds 1–8 / 1001–1008 / 2001–2008, the replay-only arm one fixed seed 0 / 1 / 2 for every round, so its 20,000 rows are reshuffled identically each round); the RL-round `.args.json` files record the argparse defaults `n_layer 4, d 256`, but the architecture comes from `--init` (every fine-tuned checkpoint is 38.28 MB, the Stage-1 size for 9.56 M parameters); eight accepted proofs write a negation as `( X → False )`, which both the reviewer's reading and the sampler's certificate count as an application. Not checked by the reviewer: Lean verdicts were not re-run, the paired evaluation seeds were not verified, pass@k only at k = 128.
