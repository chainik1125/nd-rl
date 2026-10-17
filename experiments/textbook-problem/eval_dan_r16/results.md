# eval_dan_r16: results (one seed; stopped by request)

Pre-registered in `proposal.md` (commit eb90b3e). Run 2026-10-15 03:05–04:10 UTC on the laptop CPU:
`rl-continue/.../la_T1_best12_s0_r16.pt` (sha256 in `ckpt_sha256.txt`) with Dan's `state_eval.py`
(fork 0c492902), Lean 4.35.0, k = 32, temperature 1.0, sampling seed 0, 48 steps, 256 tokens per action.
Rows in `run_rc_s0_r16/<set>.jsonl` (the 72 in the gitignored `docs/textbook-problem/textbook72/dan_eval_r16/`).
Metrics: `metrics.jsonl` from `code/textbook_problem/dan_metrics.py` (Lean-only rule; every accepted proof
re-rendered through the pinned lean_tools 3837e7e and re-checked by Lean 4.35.0).

**Charles stopped the run after one seed** (04:10 UTC, right after `rc_s0_r16 DONE`; the launcher and
the seed-1 process it had just started were killed, and seed 1's empty folder discarded). So this is
**one seed of r16 and no trajectory r8 control**: signs of life only, no comparison claim, no emergence
count against the pre-registered base. The two r8 numbers below are `best-state` r8 (2026-10-02, a
different run of the same recipe), which Dan's model card says is not the right control.

## r16 seed 0 against the pre-registered bands

| set | n | avg solve rate | ±95% (over problems) | band | any-of-32 | band | never | pinned Lean rejects |
|---|---|---|---|---|---|---|---|---|
| v0 (forall x, Carnap) | 104 | 0.346 | 0.071 | 0.33–0.45 in | 70 (67%) | 72–86 **below by 2** | 34 | 0 |
| v1 (Roy, Carr) | 80 | 0.357 | 0.079 | 0.33–0.45 in | 57 (71%) | 46–58 in | 23 | 0 |
| hand14 | 14 | 0.000 | 0.000 | 0–0.05 in | 0 | 0–2 in | 14 | 0 |
| batch3 (Pelletier, Oxford, R³) | 21 | 0.287 | 0.160 | 0.25–0.40 in | 11 (52%) | 9–14 in | 10 | 0 |
| lean_v2 | 50 | 0.388 | 0.107 | 0.38–0.50 in | 34 (68%) | 31–38 in | 16 | 0 |
| derived_plain (13 nuances) | 132 | 0.273 | 0.059 | 0.25–0.38 in | 75 (57%) | 66–78 in | 57 | 0 |
| textbook72 (sealed; aggregate) | 72 | 0.393 | 0.092 | 0.37–0.45 in | 49 (68%) | 48–56 in | 23 | 0 |

Every average is inside its band; any-of-32 on v0 is two problems under the band's floor. The pinned
renderer + Lean 4.35.0 accept all 3,648 distinct proofs Dan's in-loop judge accepted.

## Beside best-state r8 (not the pre-registered control; one seed vs one seed)

| set | r16 s0 avg | r8 s0 avg | r8 s1 avg | r16 s0 any-of-32 | r8 s0 | r8 s1 |
|---|---|---|---|---|---|---|
| v0 | 0.346 | 0.341 | 0.344 | 70 | 76 | 73 |
| v1 | 0.357 | 0.356 | 0.362 | 57 | 49 | 50 |
| batch3 | 0.287 | 0.298 | 0.327 | 11 | 10 | 12 |
| lean_v2 | 0.388 | 0.401 | 0.383 | 34 | 33 | 31 |
| derived_plain | 0.273 | 0.264 | 0.287 | 75 | 69 | 66 |
| textbook72 | 0.393 | 0.371 | 0.378 | 49 | 49 | 47 |

Per problem, on the 265 scraped problems matched by name in both runs (ad hoc, `log.md` 2026-10-15):
mean rate 0.339 (r16 s0) vs 0.341 / 0.343 (r8 s0 / s1); solved at least once 172 vs 168 (r8 s0) and 183
(either r8 seed). Problems neither r8 seed ever solved that r16 s0 solves at least 16 of 32: **0** (12
solved at least once); problems r16 s0 never solves that an r8 seed solved at least 16 of 32: 1 (23 solved
at least once by an r8 seed). Against r8 s0 alone: 1 up, 0 down at the half-the-time level; 19 newly
solved at all, 15 no longer. On the derived 132: 0 up and 1 down at the half level; 7 newly any, 10 lost any.
That is seed-to-seed churn, not a shift: at k = 32 the r8 seeds themselves differed by 3–5 problems per set.

## Length of accepted proofs, lines and term size

| set | accepted proofs | mean written lines / term size | reference (solved problems) lines / term size | excess lines / term size | r8 s0 excess lines / term size |
|---|---|---|---|---|---|
| v0 | 1,122 | 14.45 / 11.19 | 8.10 / 5.89 | 6.94 / 6.05 | 6.01 / 5.37 |
| v1 | 893 | 15.40 / 11.98 | 9.21 / 6.68 | 6.98 / 5.97 | 5.57 / 4.91 |
| batch3 | 113 | 15.49 / 11.91 | 10.91 / 8.09 | 6.42 / 5.66 | 5.53 / 4.99 |
| lean_v2 | 448 | 12.54 / 9.40 | 7.65 / 5.29 | 5.24 / 4.50 | 5.46 / 4.87 |
| derived_plain | 1,072 | 15.17 / 11.69 | 9.29 / 6.97 | 6.78 / 5.56 | 5.38 / 4.62 |
| textbook72 | – | 14.65 / 11.70 | – | – | – |

(Counts of accepted proofs are distinct proofs per row summed; see `metrics.jsonl`.) The padding found on
2026-10-02 (≈ 5.4 extra lines, mostly manufactured ∨I → ∨E case splits) is **larger after 16 rounds than
after 8** on four of five scraped sets, by about one line and one inference. One seed, so a direction,
not a claim; it is consistent with expert iteration amplifying the habit round by round.

## What the samples look like (20 read from `run_rc_s0_r16/v0.jsonl`, 10 solved and 10 unsolved, random seed 16)

- Solved proofs are correct and padded the same way as r8's: a `( X v Y ) : ORI1` line whose disjunction
  is never eliminated (`N3 | ( P v P ) : ORI1 N2`, `N5 | ( ( ~ Q ) v ( ~ ( Q > P ) ) ) : ORI1 N4`), or a full
  ∨I → ∨E split around a direct proof (the 10-line `( P & ( Q v R ) ) , ( P > ( ~ R ) ) ⊢ Q` written in
  10–13 lines where 7 suffice). `P ⊢ P` gets 32 of 32 but 4 of its 5 distinct proofs are 2–6 lines long.
- Shortest-of-32 is at or under the reference on 7 of the 10 solved.
- Unsolved: environment rejections dominate (`binder mismatch`, `unbound`, `Or.elim on non-or` — the
  model opens a box or cites a name the state does not have), then Lean rejections of structurally
  fine proofs. Two short failures stand out: `( ( P & Q ) > R ) , ( P > Q ) ⊢ ( P > R )` (7 lines, 0 of 32)
  and the curried hypothetical syllogism `⊢ ( P > Q ) > ( ( Q > R ) > ( P > R ) )` (8 lines, 0 of 32)
  while its uncurried form `( P > Q ) ⊢ ( Q > R ) > ( P > R )` is solved 8 of 32; the failed attempts
  all pad with `ORI1` first. The biconditional chain and the 12–15-line case splits fail as before.

## Conclusion (one seed)

Within the pre-registered bands on every average: on the scraped textbook sources, rounds 9–16 of expert
iteration add nothing visible over round 8 at k = 32, T 1.0 (one seed each, different runs), while Dan's own
read-outs show +3 / +9 / +3 on the sealed 72 at pass@256. The 72 here: 49 of 72 at any-of-32 for both r16 s0
and r8 s0. The r8 findings stand (gain confined to ≤ 20 reference lines; hand14 at zero; padding). Nothing
here is a comparison claim: that needs the two remaining r16 seeds and the three trajectory r8 controls
(`launch.sh` resumes, skipping finished sets).

## Caveats and selection effects

- One seed, no pre-registered control, stopped by request. Lean 4.35.0 here vs 4.34.1 in the r8 run
  (the pinned re-judge of r8's 5,906 proofs under 4.35.0 accepted all, so this does not move numbers).
- Inputs are the pre-curry-aware cut of 2026-10-02 (kept for comparability); the 72 are aggregate only.
- 4 of the 269 scraped names were not matched in both r8 seed files for the per-problem comparison.
- Leak: the r16 ladders trained on the same `rl_targets` and K12 pool as r8 (model card), and no number
  beat its band, so the 2026-10-02 audit (≤ 3 problems per set by renaming class) was not re-run.
- Row dumps are untracked like the r8 run's; `metrics.jsonl`, `log.txt` and the hashes are committed.

## Addendum: batch 4 (r16 seed 0; pre-registered in `proposal.md` "Addendum: batch 4", commit dc8eeef)

Run 2026-10-15 15:17–15:53 UTC (35 min wall), same checkpoint, evaluator, judge and settings as above, on
`inputs/batch4.jsonl` (177 rows; sha256 in `inputs_sha256.txt`): the 2026-10-01 batch 4 of premise-free
laws from Metamath (118), Isabelle `FOL/ex` (33) and Lean course repos (26), 126 with a search-found
reference proof and 51 without. Rows in `run_rc_s0_r16/batch4.jsonl` (untracked); metrics in
`metrics_batch4.jsonl` (`dan_metrics.py --sets batch4 --inputs … --refs …`, Lean-only rule). The pinned
renderer + Lean 4.35.0 accept all 846 distinct proofs Dan's in-loop judge accepted. Leak audit in
`leak_audit_batch4.md`: 0 rows in a K12, rl_targets, rl_targets_v1, transfer, transfer_v1 or heldout class,
plain or curry-aware (keys checked against the r8 audit on v0). Unreviewed set: no hand check of the
transcriptions, no second reader, no independent recount of these numbers.

### Against the pre-registered bands

| slice | n | avg solve rate | ±95% (over problems) | band | any-of-32 | band | never |
|---|---|---|---|---|---|---|---|
| all | 177 | 0.186 | 0.045 | 0.12–0.28 in | 78 (44%) | 45–85 in | 99 |
| with a reference proof | 126 | 0.255 | 0.059 | 0.18–0.35 in | 72 (57%) | 45–80 in | 54 |
| search-unproved | 51 | 0.015 | 0.024 | 0.00–0.05 in | 6 (12%) | 0–5 **above by 1** | 45 |
| reference 21+ lines | 29 | 0.024 | 0.018 | 0.00–0.08 in | 8 (28%) | 0–4 **above by 4** | 21 |
| classical-only | 54 | 0.047 | 0.039 | below non-classical: yes | 12 (22%) | | 42 |
| non-classical | 123 | 0.247 | 0.060 | | 66 (54%) | | 57 |

Both averages and the any-of-32 of the two main slices are inside their bands. The two misses are on the
small slices, upward, and each is made of 1-to-6-of-32 solves: the model found Lean-accepted proofs for 6
of the 51 problems our search (300 / 1,800 s) could not prove, and for 8 of the 29 problems whose
reference is 21+ lines. The leak audit above was run before the numbers were read, so "above the band"
does not change the reading: these are rare finds at k = 32, not solved problems.

The 6 search-unproved problems now with a Lean-accepted proof (all Metamath; `n_ok` of 32, shortest
pruned lines): pm5.44 20, 16 lines; pm5.35 1, 14; pm5.501 1, 19; pm2.82 1, 24; pm5.71 1, 26; pm5.63 1, 42
(classical-only). The 8 solved at 21+ reference lines: anor 5/32 (ref 25, shortest 27), pm4.52 3/32 (24,
28), pm4.54 3/32 (24, 25), HTPI.not_not_or_distrib 2/32 (24, 24), robo `or_iff_not_imp_left` 6/32 (22,
22), pm4.67, pm4.76, HTPI.not_or_not_distrib 1/32 each (21–24, 30–36). The model's proofs could serve as
reference proofs for the 6 after a hand check, which would make batch 4 132 proved of 177.

### By source, length and shape

| source | n | avg solve rate | ±95% | any-of-32 | never |
|---|---|---|---|---|---|
| Lean course repos | 26 | 0.325 | 0.145 | 18 (69%) | 8 |
| Metamath (Principia) | 118 | 0.166 | 0.053 | 49 (42%) | 69 |
| Isabelle FOL/ex | 33 | 0.149 | 0.092 | 11 (33%) | 22 |

The pre-registered order was Lean > Isabelle > Metamath; Isabelle and Metamath came out level (the
intervals overlap by far), Lean repos clearly first, as on lean_v2.

| reference lines | n | avg solve rate | ±95% | any-of-32 | never |
|---|---|---|---|---|---|
| 1–6 | 5 | 0.731 | 0.329 | 4 (80%) | 1 |
| 7–10 | 34 | 0.546 | 0.123 | 29 (85%) | 5 |
| 11–15 | 43 | 0.163 | 0.066 | 24 (56%) | 19 |
| 16–20 | 15 | 0.146 | 0.119 | 7 (47%) | 8 |
| 21–30 | 28 | 0.025 | 0.018 | 8 (29%) | 20 |
| 31+ | 1 | 0.000 | – | 0 | 1 |
| none (search-unproved) | 51 | 0.015 | 0.024 | 6 (12%) | 45 |

The same length cliff as on the exercise sets, but one bin earlier: on v0/v1 the r8 run's gain ran to
20 reference lines; here the rate drops from 0.55 at 7–10 lines to 0.16 at 11–15. Batch 4's 11–15-line
rows are mostly goal-level biconditionals (two conditional proofs plus ∧I), which is where the drop sits.
Premise-free rows (165): 0.171, 68 solved at least once; the 12 rows with premises: 0.385, 10 solved.

Length of accepted proofs (`metrics_batch4.jsonl`): mean written 17.0 lines / term size 13.1 against the
reference's 12.3 / 9.5 on the solved rows, excess 6.5 lines / 5.5 inferences, the same padding as on the
other sets (6.4–7.0 lines on v0, v1, batch3, derived above).

### What the samples look like (20 read from `run_rc_s0_r16/batch4.jsonl`, 10 solved and 10 unsolved, random seed 0)

- Solved proofs are correct and padded exactly as on v0: pm2.4 (6-line reference) is solved 31 of 32
  in 6 lines, but `MyNat.contrapositive` (8 lines) is solved 1 of 32 and its proof finishes the 7-line
  argument, then wraps it in an `ORI1` disjunction and an `ORE` over it; pm2.74 and pm4.72 carry an
  `ORE` whose two cases are the same line; pm4.54 and HTPI.not_not_or_distrib (24-line references) are
  proved in 25 and 24 pruned lines, the direct way, with `NEGI` / `DN` for the classical direction.
- Biconditional goals are proved as the two conditionals and an `ANDI`, as the encoding forces; when one
  direction is the hard one the rate is 1–5 of 32 (anor 5/32, pm4.72 3/32).
- Unsolved: environment rejections dominate as before (`unbound` 29 of the 99 never-solved rows'
  fail examples, `Or.elim on non-or` 11, `binder mismatch` 10, `malformed` 5, `box on non-arrow` 5), then
  one Lean rejection of a structurally fine proof (bi2.04: `IMPI N1 N1` proves A → A and the rest never
  reaches the goal). The nested biconditionals (imbi2, pm4.39, pm5.17, pm5.55, Isabelle's ¬¬-wrapped
  intuitionistic equivalences) fail at the first box: the model opens a case split on a formula that is
  not a disjunction or cites a name the state does not have.

### Conclusion (one seed, one checkpoint)

Batch 4 is harder than every exercise set (0.186 avg, 44 % solved at least once, against 0.35–0.39 and
67–71 % on v0, v1, lean_v2 and the 72) and is inside the pre-registered bands, so the state-format r16
model does transfer to premise-free laws, at about half the rate. The cliff is at 11+ reference lines,
one bin earlier than on the exercise sets, and classical-only rows are nearly unsolved (0.047). Six
search-unproved Principia theorems now have a Lean-accepted proof. No comparison claim: one seed, no
r8 control on this set, no second reader on the set itself.

**2026-10-17 follow-up** (`docs/textbook-problem/log.md`): the six were hand-checked and got shorter
Lean-accepted references from a new Lean-only prover (`ndprove.py`), which also proved 43 more of the
search-unproved rows; a second reader checked 20 rows against the sources; three LEAN-GitHub rows turned
out to be tactic states rather than printed theorems and are dropped from the candidate set. The numbers
above are unchanged (they were computed on all 177 rows). Batch 4 is now 172 proved of 174 rows
(`candidates_b4/proved_v2.jsonl`).
