# eval_dan_best_state: results

Pre-registered in `proposal.md` (commit 6898cdc). Dan's `state_eval.py` (branch `dan`, 0c492902)
samples in his step environment with Lean 4.34.1 as the in-loop judge; `code/textbook_problem/dan_metrics.py`
re-judges every accepted proof with the pinned nd_verify through strict_verify and computes the
plan's metrics from Dan's per-sample counts. Every row is in `run_best12_r8/s<seed>/<set>.jsonl`
(the 72 in the gitignored `docs/textbook-problem/textbook72/dan_eval/`). Checkpoint hashes in
`run_best12_r8/ckpt_sha256.txt`. Leak audit in `run_best12_r8/leak_audit.md`.

Protocol: k = 32, temperature 1.0, sampling seed 0, batch 256, 48 environment steps, 256 tokens per
action. Avg solve rate = mean over problems of `n_ok / n_tried` as Lean counted; "nd≠Lean" = distinct
Lean-accepted proofs that the pinned verifier rejects (Dan's known loose ⊥E rendering class), with the
rows they belong to. Those rows are not removed; the count is the caveat.

## best-state cap-12 T1 r8, seed 0 (`la_T1_best12_s0_r8.pt`, 9.56M params, lean_staten)

Run 2026-10-02 16:01–16:58 UTC on CPU.

| set | n | avg solve rate | ±95% | any-of-32 | never solved | nd≠Lean proofs (rows) |
|---|---|---|---|---|---|---|
| v0 (forall x, Carnap) | 104 | 0.341 | 0.071 | 76 (73%) | 28 | 0 |
| v1 (Roy, Carr) | 80 | 0.356 | 0.082 | 49 (61%) | 31 | 0 |
| hand14 (unsolved set) | 14 | 0.000 | 0.000 | 0 | 14 | 0 |
| batch3 (Pelletier, Oxford, R³) | 21 | 0.298 | 0.158 | 10 (48%) | 11 | 0 |
| lean_v2 (other session's Lean-sourced, 47 + 3) | 50 | 0.401 | 0.106 | 33 (66%) | 17 | 1 (1) |
| derived_plain (13 non-prefix nuances) | 132 | 0.264 | 0.059 | 69 (52%) | 63 | 0 |
| textbook72 (sealed; aggregate only) | 72 | 0.371 | 0.088 | 49 (68%) | 23 | 1 (1) |

Derived plain set by nuance (n = 10, distractor_scaling 12):

| nuance | avg solve rate | any-of-32 |
|---|---|---|
| substitution | 0.456 | 7 |
| line_budget | 0.434 | 6 |
| curry | 0.419 | 9 |
| no_dn | 0.397 | 8 |
| force_ore | 0.322 | 6 |
| permutation | 0.319 | 5 |
| wrappers | 0.309 | 6 |
| forward_control | 0.291 | 6 |
| near_miss | 0.159 | 4 |
| demorgan | 0.156 | 4 |
| distractor_scaling | 0.102 | 3 |
| conjoined | 0.075 | 3 |
| negated_conjunction | 0.025 | 2 |

### Against the pre-registered bands (seed 0)

| set | expected avg | got | expected any-of-32 | got |
|---|---|---|---|---|
| v0 | 0.30–0.50 | 0.341 in band | 50–70 % | 73 % above |
| v1 | 0.15–0.35 | 0.356 just above | 35–55 % | 61 % above |
| hand14 | 0.00–0.05 | 0.000 | 0–3 | 0 |
| batch3 | 0.05–0.20 | 0.298 above | 20–45 % | 48 % just above |
| lean_v2 | 0.25–0.45 | 0.401 in band | 45–65 % | 66 % at the edge |
| derived_plain | 0.15–0.35 | 0.264 in band | 35–55 % | 52 % in band |
| textbook72 | 0.25–0.45 | 0.371 in band | 30–45 of 72 | 49 above |

"Above the bands" fired on v0, v1, batch3 and textbook72, so the proposal's leak rule was applied
before anything else (`leak_audit.md`): the Stage-1 pool (K12, md5 verified against Dan's record),
Dan's rl_targets, rl_targets_v1, transfer, transfer_v1 and heldout were audited by renaming class
against every set; at most 3 problems in any set (2 of 104 on v0, 1 of 72) sit in a class those
pools contain. The results stand as measured. Average solve rates landed in their bands everywhere
except batch3; what the bands under-predicted is the breadth: more problems are solved at least once,
at lower per-problem rates (v0 median per-problem rate 0.47 among solved; 28 solved problems below
0.25, 24 at 0.75 or above).

### What the samples look like (20 read from `s0/v0.jsonl`, 10 solved and 10 unsolved, random)

Accepted proofs are correct but padded: mean written length 13.4 lines against reference minima of
5–10, with unused ∨I lines such as `( P v ( ( Q & Q ) v ( R & S ) ) ) : ORI1` inserted mid-proof, a
habit the ladder's reward (any accepted proof) does not penalise. Failures split between Lean rejecting
a parsed proof (832 of the v0 samples) and the environment rejecting the action syntax (unbound names
396, binder mismatch 344, Or.elim on a non-disjunction 264, premise out of position 96). Unsolved v0
problems are the longer ones (reference lengths 9–29 in the 10 read).

### Caveats

- Seed 0 only in this section; seeds 1 and 2 follow below when done. Still no comparison claim
  against Robbie's pretrains (one seed each, different protocol and token budget).
- Judge of record is Lean in the loop; the pinned verifier disagrees on 2 accepted proofs (one lean_v2
  row, one textbook72 row). The derived prefix nuances (8) and the three marker-word nuances were not
  run; the derived numbers here are the 13 plain-sequent nuances.
- The 13-line mean on accepted proofs means a 400-ND-token cap would not bind here, but it also means
  line_budget's 0.434 is from the 6 problems whose distinct accepted proofs met the budget.

## Seeds 0 and 1 (seed 2 cancelled)

Seed 1 (`la_T1_best12_s1_r8.pt`) ran 2026-10-02 16:58–18:02 UTC. Seed 2 was started and stopped at
Charles's request at 18:10 UTC before it had written any set, then cancelled outright (`status.md`);
the experiment ends with two seeds. Values are the mean over seeds with the min–max in brackets; avg solve rate is per the pinned
re-judging in `dan_metrics.py`.

| set | n | avg solve rate (s0–s1) | any-of-32 (s0–s1) |
|---|---|---|---|
| v0 | 104 | 0.343 (0.341–0.344) | 74.5 (73–76) |
| v1 | 80 | 0.359 (0.356–0.362) | 49.5 (49–50) |
| hand14 | 14 | 0.000 | 0 |
| batch3 | 21 | 0.312 (0.298–0.327) | 11.0 (10–12) |
| lean_v2 | 50 | 0.392 (0.383–0.401) | 32.0 (31–33) |
| derived_plain | 132 | 0.276 (0.264–0.287) | 67.5 (66–69) |
| textbook72 | 72 | 0.375 (0.371–0.378) | 48.0 (47–49) |

Seed-to-seed spread is within ±3 problems on every set and within 0.03 in avg solve rate, inside the
pre-registered ±5 expectation for v0. Two seeds support "signs of life" only; a comparison claim would need a third, which was not run.

## Padding analysis (2026-10-02, analysis only; `code/textbook_problem/padding_analysis.py`, `analysis/padding.{json,md}`)

Over the 5,231 distinct accepted RL proofs (both seeds, six sets) the mean written length is 13.5 lines against
8.1 reference, an excess of 5.4 lines that is nearly constant across reference length (5.4 / 5.1 / 6.1 / 5.5 lines
at 1–6 / 7–9 / 10–13 / 14–20 reference lines). The excess decomposes as: manufactured case splits 3.9 lines (an
∨E on a disjunction the proof itself made by ∨I from a line already in scope, counted with its two boxes; 49 % of
accepted proofs contain one, 3,232 blocks, 252 of them opened after the goal was already derived), dead lines
never cited 1.1 (39 % of proofs; the dead lines are mostly AS / R / ∨I of abandoned splits), reiterations 0.2,
re-derivations 0.1, everything else 0.2. Only 15 % of accepted proofs are free of all four patterns. The two seeds
pad by the same amount (13.6 vs 13.4 lines) with different styles (seed 0 56 % manufactured splits, seed 1 41 %
with more dead lines). The pretrains do not pad: d384 5.2 written vs 5.1 reference, 93 % of accepted samples at
or below the reference, no manufactured splits, 1 % with a dead line (d768 the same).

Origin: Dan's K12 pretraining pool (155,000 proofs) has no dead lines but 11.4 % of its proofs contain a
manufactured split, none at lengths 2–6 and 27–29 % at lengths 10–12; 17 % contain a reiteration. The cap-6 pool
the pretrains saw has no such splits, which matches the pretrains' zero. So the generator pads its long proofs to
reach the length target, the cap-12 pretraining taught the habit at an 11 % rate, and expert iteration with an
any-accepted-proof reward raised it to 49 % and added dead lines, which the pool never contains.

Shortest-of-k (either seed, 64 samples): the shortest accepted proof per problem averages 9.8 lines against 8.6
reference on the 183 solved scraped problems; it is at or below the reference on 132 (72 %), within 2 lines on
159 (87 %), and Dan's pruned length is at or below the reference on 153 (84 %). By length bin: 47 of 54 at
1–6, 97 of 122 at 7–9, 38 of 67 at 10–13, 6 of 20 at 14–20. No scraped problem is solved below its (search-minimal)
reference; 5 derived rows are, by up to 9 lines, because derived references are surgery products, not minima.

Step cap: of 25,664 attempts, 236 reached the 48-step cap; of 17,255 failed episodes, 211 (1.2 %) ended on the
cap and 267 on action truncation, against 5,268 Lean rejections and 3,285 unbound names. On the 133 problems
unsolved by both seeds, 154 of 10,304 failed episodes (1.5 %) hit the cap; 40 problems had at least one and 7
had 8 or more of 64 (the worst, Calgary ¬¬((P → ¬P) ∧ (¬P → P)), (Q ∨ P) ∨ Q ⊢ (Q → P) ∧ Q, 22 of 64, is a loop
on contradictory premises, not length). On unsolved problems of 14+ reference lines the failures are unbound
names, ∨E on a non-disjunction, Lean rejections, binder mismatches and premise-position errors; the longest
accepted proof is 44 lines. The step-cap-collision hypothesis is rejected: the cap explains at most 1.5 % of
failures, and the padding is additive (about 5 lines), not proportional, so it does not reach the cap on long
problems either.

## Lean-only re-judge and term size (2026-10-14; `code/textbook_problem/dan_metrics.py` ported to the Lean-only rule, `run_best12_r8/../metrics_lean.jsonl`)

`dan_metrics.py` no longer imports the retired nd_verify. Every accepted proof (5,906 distinct
(prompt, proof) pairs over both seeds and all seven sets) was re-rendered through the pinned lean_tools
(main 3837e7e) and re-checked by Lean 4.35.0: **all 5,906 accepted**, so the pinned renderer and Dan's
in-loop renderer (fork 0c492902, Lean 4.34.1 at the time) agree on every proof, and the "nd≠Lean"
column above is void under the current rule. Avg solve rate, any-of-32 and never-solved reproduce the
tables above exactly. New columns: mean length of the accepted proofs in lines and in Dan's proof-term
size (`lean.term_size`, one per inference; premises and reiterations free), the reference's for the
problems solved, and the excess. Term size is reported beside line counts, as the plan asks, never
instead of them. The 72 keep no reference column (sealed; aggregate only).

| run | set | n | avg solve rate | ±95% | any-of-32 | never | accepted: mean lines / term size | reference (solved): lines / term size | excess: lines / term size |
|---|---|---|---|---|---|---|---|---|---|
| best12_r8_s0 | v0 | 104 | 0.341 | 0.071 | 76 (73%) | 28 | 13.44 / 10.49 | 8.39 / 6.14 | 6.01 / 5.37 |
| best12_r8_s0 | v1 | 80 | 0.356 | 0.082 | 49 (61%) | 31 | 13.38 / 10.34 | 8.37 / 5.88 | 5.57 / 4.91 |
| best12_r8_s0 | hand14 | 14 | 0.000 | 0.000 | 0 (0%) | 14 | – | – | – |
| best12_r8_s0 | batch3 | 21 | 0.298 | 0.158 | 10 (48%) | 11 | 15.27 / 11.85 | 10.7 / 7.7 | 5.53 / 4.99 |
| best12_r8_s0 | lean_v2 | 50 | 0.401 | 0.106 | 33 (66%) | 17 | 12.91 / 9.96 | 7.52 / 5.18 | 5.46 / 4.87 |
| best12_r8_s0 | derived_plain | 132 | 0.264 | 0.059 | 69 (52%) | 63 | 13.89 / 10.86 | 8.97 / 6.69 | 5.38 / 4.62 |
| best12_r8_s0 | textbook72 | 72 | 0.371 | 0.088 | 49 (68%) | 23 | 13.83 / 10.73 | – | – |
| best12_r8_s1 | v0 | 104 | 0.344 | 0.069 | 73 (70%) | 31 | 13.5 / 10.6 | 8.08 / 5.85 | 5.55 / 4.97 |
| best12_r8_s1 | v1 | 80 | 0.362 | 0.085 | 50 (62%) | 30 | 13.24 / 10.08 | 8.68 / 6.28 | 5.11 / 4.45 |
| best12_r8_s1 | hand14 | 14 | 0.000 | 0.000 | 0 (0%) | 14 | – | – | – |
| best12_r8_s1 | batch3 | 21 | 0.327 | 0.164 | 12 (57%) | 9 | 15.27 / 11.93 | 10.33 / 7.42 | 4.9 / 4.47 |
| best12_r8_s1 | lean_v2 | 50 | 0.383 | 0.111 | 31 (62%) | 19 | 12.75 / 9.61 | 7.45 / 5.16 | 5.02 / 4.46 |
| best12_r8_s1 | derived_plain | 132 | 0.287 | 0.063 | 66 (50%) | 66 | 13.37 / 10.32 | 8.78 / 6.6 | 4.81 / 4.08 |
| best12_r8_s1 | textbook72 | 72 | 0.378 | 0.093 | 47 (65%) | 25 | 12.91 / 10.02 | – | – |

Reading: the padding found above (≈ 5.4 extra lines per accepted proof) is almost as large in term-size
units (≈ 4.5–5.4 extra inferences), because the manufactured ∨I → ∨E case split costs one introduction
plus an elimination worth 3, and only the dead reiterations are free. So the excess is real inference,
not line-splitting. The line count overstates the reference proofs by about a quarter (term size ≈ 0.73 ×
lines on the solved problems) and the model's proofs by a little less (≈ 0.78 ×): the model spends a
smaller share of its lines on premises and reiterations than the references do.
