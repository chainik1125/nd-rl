# textbook_transfer — results

Pre-registered in `proposal.md` (commit 7a6770f, 2026-10-14, before any sampling). Run 2026-10-14 20:31Z to 2026-10-15 02:51Z on
the laptop CPU, $0: 20 models × 7 sets × 8 samples = 75,680 samples (40,849 complete proofs), 12.3 h of sampler wall time
inside 6.3 h of clock (two workers; two restarts for memory, `status.md`). Every proof judged once by Lean 4.35.0 through the
pinned `lean_tools` (`code/finetuning/judge_samples.py` via `analyze_transfer.py`); per-problem verdicts in `run/judged/<model>.json`
for the scraped sets and, for the sealed 72, in the gitignored `docs/textbook-problem/textbook72/finetuning_transfer/judged/`
(aggregate only here). Raw samples: `run/samples/<model>/<set>/samples.jsonl` (gitignored, local). Summary: `run/summary.json`,
`run/summary.md`, figure `run/transfer.png`. Models and adapter md5s: `models.json`. 24 raw samples read from v0 and lean_v2
across eight models before this write-up (accepted proofs are well-formed; rejected ones carry real errors: a misapplied IMPE,
a wrong ANDE conjunct, an IMPE on `(Q & P)` against a premise `(P & Q)`, a bogus DN); 42 more were read for `elicit_frontier`.

Protocol: 8 proofs per problem, temperature 0.8, Dan's `env_generate` (gate off, 48 steps, 256 tokens per action), sampling seed 0,
`--sample_batch 256` for the first 4 models and 19 of the next model's sets, 64 after the memory restart (same k, T and seed; the
batch only changes which prompts share a wave, `status.md` 22:07Z). Avg solve rate = mean over problems of accepted/8; ± is a 95 %
normal interval over problems; the bracket is the number of problems solved at least once. "In-stream" is the same adapter's avg
solve on the 128 held-out theorems of its own fine-tuning stream (`elicit_frontier/results.md`). Gap fraction = (model − base
untrained) / (r8 untrained − base untrained), same seed and set. "Emerged" = problems the same checkpoint's untrained model solved
0/8 and the adapter solves ≥ 4/8.

**Reviewer recount (`run/recount.md`, independent agent working from the raw files only, summary read last):** every one of the
140 (model, set) cells complete (8 samples per row, n as stated, Lean 4.35.0 in all 40 judged files); every avg solve rate,
interval, any-of-8 and emergence count reproduced (rates within 4-decimal rounding, counts exactly; 13 gap fractions differ by
≤ 0.0009 from rounding order); a 40-row / 191-proof Lean re-judge of the scraped sets matched the per-theorem accepted counts
40/40. Reviewer's caveats: hand14 is uninformative (0 accepted for every model, 7.5 % of its samples complete); about half of
all samples are incomplete (LEANPARSE) and count as failures; batch3 and lean_v2 intervals are wide; two ladder seeds, one
sampling seed.

## Headline

Fine-tuning the Stage-1 base on RL's generator-theorem proofs transfers partly to textbook problems, and the amount is the same in
both ladder seeds: flat up to k = 1,000, then rising to **0.44 of the base-to-r8 gap on the 72 at k = 100,000** (0.254 / 0.252 avg
solve against 0.142 / 0.151 untrained and 0.394 / 0.380 for r8), with 6 newly emerged problems per seed. On the scraped sets the
ceiling adapter recovers 0.39 to 0.65 of the gap. Every r8 adapter scores below the untrained r8 on the 72 (by 0.014 to 0.082) and
emerges nothing. hand14 stays at 0 for all 20 models. Two seeds: "signs of life" by CLAUDE.md, not a comparison claim.

## All 20 models × 7 sets (avg solve ± 95 % over problems, problems solved at least once in brackets)

| model | in-stream | textbook72 (72) | v1 (80) | v0 (104) | lean_v2 (50) | batch3 (21) | derived_plain (132) | hand14 (14) |
|---|---|---|---|---|---|---|---|---|
| base_s0_untrained | 0.007 | 0.142 ± 0.070 (18) | 0.092 ± 0.050 (18) | 0.158 ± 0.057 (30) | 0.110 ± 0.066 (13) | 0.077 ± 0.099 (3) | 0.080 ± 0.035 (24) | 0.000 ± 0.000 (0) |
| base_s0_k100 | 0.031 | 0.132 ± 0.068 (16) | 0.083 ± 0.043 (18) | 0.123 ± 0.049 (28) | 0.105 ± 0.058 (15) | 0.071 ± 0.075 (4) | 0.087 ± 0.035 (29) | 0.000 ± 0.000 (0) |
| base_s0_k1000 | 0.107 | 0.148 ± 0.065 (22) | 0.123 ± 0.052 (24) | 0.162 ± 0.055 (34) | 0.135 ± 0.069 (17) | 0.083 ± 0.076 (5) | 0.116 ± 0.042 (35) | 0.000 ± 0.000 (0) |
| base_s0_k10000 | 0.284 | 0.200 ± 0.076 (28) | 0.163 ± 0.064 (26) | 0.217 ± 0.063 (45) | 0.200 ± 0.087 (20) | 0.137 ± 0.121 (6) | 0.165 ± 0.052 (39) | 0.000 ± 0.000 (0) |
| base_s0_k100000 | 0.335 | 0.254 ± 0.084 (31) | 0.216 ± 0.072 (34) | 0.252 ± 0.069 (43) | 0.268 ± 0.094 (24) | 0.161 ± 0.123 (7) | 0.193 ± 0.057 (43) | 0.000 ± 0.000 (0) |
| base_s1_untrained | 0.015 | 0.151 ± 0.071 (19) | 0.119 ± 0.057 (18) | 0.131 ± 0.050 (32) | 0.140 ± 0.069 (17) | 0.077 ± 0.093 (3) | 0.090 ± 0.036 (26) | 0.000 ± 0.000 (0) |
| base_s1_k100 | 0.024 | 0.142 ± 0.070 (17) | 0.147 ± 0.066 (19) | 0.136 ± 0.051 (30) | 0.133 ± 0.069 (16) | 0.066 ± 0.069 (4) | 0.088 ± 0.036 (28) | 0.000 ± 0.000 (0) |
| base_s1_k1000 | 0.071 | 0.168 ± 0.071 (22) | 0.152 ± 0.062 (24) | 0.138 ± 0.051 (31) | 0.193 ± 0.081 (21) | 0.107 ± 0.095 (6) | 0.100 ± 0.039 (32) | 0.000 ± 0.000 (0) |
| base_s1_k10000 | 0.257 | 0.203 ± 0.073 (28) | 0.178 ± 0.066 (29) | 0.243 ± 0.063 (49) | 0.182 ± 0.082 (20) | 0.143 ± 0.103 (8) | 0.140 ± 0.045 (42) | 0.000 ± 0.000 (0) |
| base_s1_k100000 | 0.336 | 0.252 ± 0.082 (30) | 0.219 ± 0.072 (36) | 0.290 ± 0.071 (49) | 0.287 ± 0.103 (23) | 0.274 ± 0.162 (8) | 0.196 ± 0.057 (46) | 0.000 ± 0.000 (0) |
| r8_s0_untrained | 0.854 | 0.394 ± 0.096 (44) | 0.383 ± 0.090 (46) | 0.361 ± 0.077 (63) | 0.410 ± 0.121 (26) | 0.292 ± 0.164 (9) | 0.292 ± 0.066 (61) | 0.000 ± 0.000 (0) |
| r8_s0_k100 | 0.720 | 0.323 ± 0.091 (35) | 0.330 ± 0.084 (40) | 0.350 ± 0.077 (57) | 0.370 ± 0.112 (29) | 0.268 ± 0.181 (7) | 0.246 ± 0.062 (54) | 0.000 ± 0.000 (0) |
| r8_s0_k1000 | 0.678 | 0.312 ± 0.090 (38) | 0.311 ± 0.082 (43) | 0.315 ± 0.074 (55) | 0.318 ± 0.098 (29) | 0.298 ± 0.170 (9) | 0.237 ± 0.061 (53) | 0.000 ± 0.000 (0) |
| r8_s0_k10000 | 0.721 | 0.344 ± 0.091 (42) | 0.369 ± 0.090 (44) | 0.322 ± 0.073 (63) | 0.420 ± 0.120 (28) | 0.262 ± 0.160 (8) | 0.267 ± 0.060 (66) | 0.000 ± 0.000 (0) |
| r8_s0_k100000 | 0.730 | 0.332 ± 0.090 (39) | 0.336 ± 0.083 (44) | 0.338 ± 0.076 (60) | 0.383 ± 0.121 (25) | 0.292 ± 0.175 (9) | 0.267 ± 0.063 (60) | 0.000 ± 0.000 (0) |
| r8_s1_untrained | 0.859 | 0.380 ± 0.096 (39) | 0.369 ± 0.090 (45) | 0.385 ± 0.077 (66) | 0.400 ± 0.117 (29) | 0.381 ± 0.189 (10) | 0.309 ± 0.069 (58) | 0.000 ± 0.000 (0) |
| r8_s1_k100 | 0.621 | 0.316 ± 0.086 (36) | 0.322 ± 0.087 (39) | 0.352 ± 0.075 (59) | 0.388 ± 0.116 (28) | 0.256 ± 0.153 (10) | 0.262 ± 0.062 (55) | 0.000 ± 0.000 (0) |
| r8_s1_k1000 | 0.693 | 0.321 ± 0.092 (36) | 0.334 ± 0.087 (41) | 0.358 ± 0.077 (59) | 0.335 ± 0.110 (26) | 0.309 ± 0.162 (11) | 0.290 ± 0.066 (59) | 0.000 ± 0.000 (0) |
| r8_s1_k10000 | 0.711 | 0.366 ± 0.098 (41) | 0.370 ± 0.090 (45) | 0.326 ± 0.074 (59) | 0.380 ± 0.118 (27) | 0.345 ± 0.171 (11) | 0.273 ± 0.064 (58) | 0.000 ± 0.000 (0) |
| r8_s1_k100000 | 0.723 | 0.349 ± 0.094 (40) | 0.386 ± 0.091 (42) | 0.376 ± 0.075 (64) | 0.367 ± 0.113 (29) | 0.327 ± 0.170 (10) | 0.277 ± 0.066 (59) | 0.000 ± 0.000 (0) |

![transfer](run/transfer.png)

## Gap fractions and emergence counts (same seed; r8 "emerged" is against the untrained r8)

**textbook72** (gap = r8 untrained − base untrained: seed 0 0.252, seed 1 0.229)

| k | base s0 gap fraction | base s0 emerged | base s1 gap fraction | base s1 emerged | r8 s0 gap fraction | r8 s0 emerged | r8 s1 gap fraction | r8 s1 emerged |
|---|---|---|---|---|---|---|---|---|
| k100 | -0.04 | 0 | -0.04 | 0 | 0.72 | 0 | 0.72 | 0 |
| k1000 | 0.02 | 0 | 0.08 | 1 | 0.68 | 0 | 0.74 | 0 |
| k10000 | 0.23 | 1 | 0.23 | 3 | 0.80 | 0 | 0.94 | 0 |
| k100000 | 0.44 | 6 | 0.44 | 6 | 0.75 | 0 | 0.86 | 1 |

**v1** (gap = r8 untrained − base untrained: seed 0 0.291, seed 1 0.250)

| k | base s0 gap fraction | base s0 emerged | base s1 gap fraction | base s1 emerged | r8 s0 gap fraction | r8 s0 emerged | r8 s1 gap fraction | r8 s1 emerged |
|---|---|---|---|---|---|---|---|---|
| k100 | -0.03 | 0 | 0.11 | 0 | 0.82 | 0 | 0.81 | 0 |
| k1000 | 0.11 | 0 | 0.13 | 0 | 0.75 | 0 | 0.86 | 0 |
| k10000 | 0.24 | 2 | 0.24 | 4 | 0.95 | 0 | 1.01 | 1 |
| k100000 | 0.42 | 7 | 0.40 | 4 | 0.84 | 0 | 1.07 | 1 |

**v0** (gap = r8 untrained − base untrained: seed 0 0.203, seed 1 0.254)

| k | base s0 gap fraction | base s0 emerged | base s1 gap fraction | base s1 emerged | r8 s0 gap fraction | r8 s0 emerged | r8 s1 gap fraction | r8 s1 emerged |
|---|---|---|---|---|---|---|---|---|
| k100 | -0.17 | 0 | 0.02 | 0 | 0.95 | 1 | 0.87 | 0 |
| k1000 | 0.02 | 1 | 0.03 | 1 | 0.78 | 0 | 0.90 | 0 |
| k10000 | 0.29 | 2 | 0.44 | 3 | 0.81 | 0 | 0.77 | 0 |
| k100000 | 0.47 | 6 | 0.63 | 7 | 0.89 | 0 | 0.97 | 0 |

**lean_v2** (gap = r8 untrained − base untrained: seed 0 0.300, seed 1 0.260)

| k | base s0 gap fraction | base s0 emerged | base s1 gap fraction | base s1 emerged | r8 s0 gap fraction | r8 s0 emerged | r8 s1 gap fraction | r8 s1 emerged |
|---|---|---|---|---|---|---|---|---|
| k100 | -0.02 | 0 | -0.03 | 0 | 0.87 | 0 | 0.95 | 0 |
| k1000 | 0.08 | 1 | 0.20 | 0 | 0.69 | 0 | 0.75 | 0 |
| k10000 | 0.30 | 3 | 0.16 | 0 | 1.03 | 0 | 0.92 | 0 |
| k100000 | 0.53 | 6 | 0.57 | 2 | 0.91 | 0 | 0.88 | 0 |

**derived_plain** (gap = r8 untrained − base untrained: seed 0 0.212, seed 1 0.219)

| k | base s0 gap fraction | base s0 emerged | base s1 gap fraction | base s1 emerged | r8 s0 gap fraction | r8 s0 emerged | r8 s1 gap fraction | r8 s1 emerged |
|---|---|---|---|---|---|---|---|---|
| k100 | 0.04 | 0 | -0.01 | 0 | 0.79 | 0 | 0.79 | 0 |
| k1000 | 0.17 | 0 | 0.05 | 1 | 0.74 | 0 | 0.91 | 0 |
| k10000 | 0.40 | 4 | 0.23 | 4 | 0.88 | 2 | 0.83 | 0 |
| k100000 | 0.54 | 7 | 0.48 | 9 | 0.88 | 2 | 0.85 | 1 |

## Against the pre-registered numbers (`proposal.md`)

| expectation | got | verdict |
|---|---|---|
| base untrained on the 72: 0.08–0.25 | 0.142 / 0.151 | in band |
| r8 untrained on the 72: 0.30–0.45 | 0.394 / 0.380 (Dan's s0 r8 at k 32, T 1: 0.371) | in band |
| base k = 100 within 0.03 of untrained on the 72 | −0.010 / −0.009 | holds |
| base k = 100,000 on the 72: + 0.2 to 0.6 of the gap | 0.44 / 0.44 | holds, mid-band |
| base ladder monotone in k on the 72 (ties within 0.02) | s0 0.132 ≤ 0.148 ≤ 0.200 ≤ 0.254; s1 0.142 ≤ 0.168 ≤ 0.203 ≤ 0.252 | holds in both seeds (v0 s0 breaks it: k = 100 is 0.035 below untrained) |
| r8 adapters on the 72: untrained − 0.03 to − 0.12 at every k | s0 −0.071 / −0.082 / −0.050 / −0.062; s1 −0.064 / −0.059 / −0.014 / −0.031 | holds except r8 s1 k = 10,000 (−0.014, smaller drop than the band) |
| any r8 adapter > untrained r8 + 0.03 on the 72 | none (largest: −0.014) | not triggered |
| hand14: 0–1 of 14 for every model | 0 of 14 for all 20 | holds |

What we conclude, by the proposal's cases: **0.2–0.5 → partial transfer.** The in-stream gain is not stream-specific fitting
(rival i fails: the ceiling adapter moves the 72 by +0.11 in both seeds, 6 emerged problems each) and not confined to the short
scraped forms (rival ii fails: the 72 and v1 move by nearly the same fraction as the seed-split v0 and lean_v2, 0.40–0.44 against
0.46–0.63; batch3 moves in both seeds, 0.161 / 0.274 against 0.077, n = 21). M1's k50 therefore concerns a capability that reaches textbook problems, with roughly half
of r8's textbook advantage over the base recoverable from 256 generator proofs and 100,000 random adapter entries, and the other
half not. The r8 rows confirm what the frontier saw in-stream: fine-tuning r8 on proofs it already produces lowers it everywhere,
most at k ≤ 1,000 (the high small-k learning rates, 0.3–1.0), least at k = 10,000.

## Shape of the transfer

- **Loss-frontier budgets do not transfer; solve-frontier budgets do.** The frontier's loss k50 for the base was 442 / 707
  entries and its solve k50 2,500 / 6,000. On textbook sets nothing moves until k = 10,000 (gap fraction 0.23 in both seeds on the
  72), i.e. transfer needs the budgets that moved in-stream solve, one to two decades right of the budgets that moved in-stream loss.
- **In-stream vs out-of-stream at the ceiling:** base k = 100,000 reaches 0.335 / 0.336 in-stream (from 0.007 / 0.015, gap to
  r8's 0.854 / 0.859 closed by 0.39 / 0.38) and 0.254 / 0.252 on the 72 (gap closed 0.44). The two fractions are close: whatever
  fraction of r8's advantage the adapter recovers, it recovers about the same fraction on the stream and on the textbooks.
- **Emergence:** base k = 100,000 turns 6 (s0) and 6 (s1) of the 72 from 0/8 to ≥ 4/8; k = 10,000 1 and 3; r8 adapters 0 or 1 on
  any set. On the scraped sets the ceiling adapter emerges 4–9 problems per set (table above).
- **Per-problem intervals are ± 0.07–0.10 on the 72**, so adjacent rungs are not separable within a seed; the evidence is the
  agreement of the two seeds at every rung (72: |s0 − s1| ≤ 0.02 at k = 100, 1,000, 10,000, 100,000).

## Selection effects and caveats

- Adapter learning rates were chosen on the stream's validation split (never on any set here); every point in `models.json` is at
  a grid edge of the run-2 two-point grid (as in `elicit_frontier/results.md`). Mask seed 0 only; the frontier's mask-seed spread was
  ≤ 0.06 in-stream at k ≥ 100.
- The full fine-tunes are missing: their 38 MB states were dropped from the Kaggle tarball and are not on Kaggle; k = 100,000
  (loss gap closure 0.97–1.00 in-stream) stands in. `docs/finetuning/questions.md` 23.
- The stream's theorems are the ones RL reached (frontier proposal); the textbook sets were chosen by the `textbook-problem`
  workstream. Leak audit: 0 renaming-class matches between the six stream files and every set here (`audit.json`).
- v0 and lean_v2 are the plan's seed split (allowed for fine-tuning, never used by `elicit_frontier`); v1, hand14, batch3 and
  derived_plain are the test split; derived_plain is scored as plain sequents by Lean only (no structural nuance checks).
- Dan's r8 numbers in `eval_dan_best_state` (k 32, T 1.0, Lean 4.34.1 gate then ND re-judge) are context, not a comparison.
- Timing: base models 11–56 min, r8 models 24–63 min on 3 threads each, with intermittent 5–20× slowdowns when the two workers'
  memory pushed the 16 GB laptop into its compressor (`status.md`); the slowdowns change nothing in the samples.
- Two seeds, one adapter per budget: signs of life. A claim needs the third ladder seed (stream s2 is built).
