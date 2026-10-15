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
