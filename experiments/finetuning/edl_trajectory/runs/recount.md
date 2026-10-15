# Independent recount: edl_trajectory rerun of 2026-10-15

Reviewer recount of every number from the raw run files in `experiments/finetuning/edl_trajectory/runs/` (28 `*.jsonl`,
`kernel_status_s{0,1}.md`, `kernel_summary_s{0,1}.json`). The first analysis (`runs/analysis.json`, `runs/analysis.md`) was
opened only at step 5. Recount script run as `uv run python` from `code/`, kept in the session scratchpad (not in the repo).
Definitions follow `proposal.md` (Measures; addendum 2026-10-15): EDL_bits = (prequential_nats − stream_tokens × L_test) / ln 2,
per example ÷ 128; n = 128 examples per stream; 2 ladder seeds; 3 orderings on the new stream, 1 on the control stream.

## 1. Completeness

- 28 files present, exactly the expected set: `new_{base,r2,r4,r8}_s{0,1}_o{0,1,2}` (24) and `ctrl_{base,r8}_s{0,1}_o0` (4).
- Every file: 6 rows, 5 `block` rows with (prefix, block) = (0,[0,8]), (8,[8,16]), (16,[16,32]), (32,[32,64]), (64,[64,128]) in
  that order, then one `final` row as the last line. Final `steps` = 32 in all 28.
- Every row in every file: `n` 128, `device` cuda, `arm` full, `lr` 3e-4, `epochs` 2.0, `torch` 2.11.0+cu128, `order_seed`
  equal to the file's `o`, `train`/`held` = `stream_<new|ctrl>_<train|held>.jsonl`.
- Checkpoints match tag and seed in all 28: `stage1_best12_s<seed>_b1200.pt` for base, `la_T1_best12_s<seed>_r<k>.pt` for r2/r4/r8.
- Note on the `seed` field: it is 0 in every row of every file, including the s1 files. In `code/finetuning/edl_mock.py` `--seed`
  is the torch training seed (default 0), not the ladder seed; the ladder seed enters through the checkpoint name and the
  per-seed stream directory (`kaggle_shards/s<i>/edl_f2_kernel.py` `grid()`: `D = .../streams/s{s}`, with `ND_SEEDS` defaulting
  to "0" in the s0 shard and "1" in the s1 shard). The two seeds' streams are different files (local copies `data/s0/` and
  `data/s1/` have different md5s; stream tokens 32,968 vs 32,165 on new, 23,679 vs 22,823 on ctrl). So the field is as designed,
  not a mislabel; it only means the same torch seed was used in all runs.
- Sum of `block_tokens` = `stream_tokens` in all 28 (max abs difference 0). Sum of `block_nats` = `prequential_nats` in all 28
  (max abs difference 0.0, exact to the printed digits).
- Block-0 `block_bits_per_example` equals `block_nats / ln 2 / 8` in all 28 (max abs difference 0).
- `kernel_status_s0.md`: grid 14, ok 14, failed 0, pending 0, ends `DONE 2026-10-15T03:39:06Z` (started 03:31:14Z, device cuda,
  2 GPUs, 2 workers, elapsed 0.13 h). `kernel_status_s1.md`: grid 14, ok 14, failed 0, pending 0, ends `DONE 2026-10-15T03:44:41Z`
  (started 03:35:37Z, elapsed 0.15 h). Both report the expected 14 ok / 0 failed.
- `kernel_summary_s{0,1}.json`: 14 rows each, run names exactly the 14 expected per shard; `prequential_nats`, `stream_tokens`,
  `L_test_nats_per_token`, `edl_bits_per_example`, `prequential_bits_per_example`, `secs`, `ckpt` identical to the jsonl final
  rows; their `block0_bits` and `start_held_nats_per_token` identical to the jsonl block-0 row.
- Wall clock: 34–72 s per run (sum 1,658 s over 28 runs), far under the addendum's 14 min/run expectation and its 30 min re-cut trigger.

## 2. Recomputation of the headline quantities

From the block rows and each final row's `L_test_nats_per_token`:
- EDL per example recomputed vs the file's `edl_bits_per_example`: max abs difference 0.0 (28/28).
- Prequential bits per example recomputed vs the file's `prequential_bits_per_example`: max abs difference 0.0 (28/28).
The files' own summary fields are therefore consistent with their own block rows.

## 3. Tables (bits per example unless stated; n = 128 examples; new stream: 3 orderings per cell, 1 seed per table)

### Seed 0, new stream

| tag  | EDL o0 | EDL o1 | EDL o2 | mean  | min    | max   | range | SD    | preq/ex mean | L_test mean (nats/tok) | block-0 bits/ex mean |
|------|-------:|-------:|-------:|------:|-------:|------:|------:|------:|-------------:|-----------------------:|---------------------:|
| base | 4.748  | 5.904  | 5.679  | 5.444 | 4.748  | 5.904 | 1.157 | 0.613 | 26.147 | 0.05572 | 38.002 |
| r2   | 1.132  | 1.862  | 2.298  | 1.764 | 1.132  | 2.298 | 1.166 | 0.589 | 20.466 | 0.05033 | 23.701 |
| r4   | 0.097  | 0.361  | 2.314  | 0.924 | 0.097  | 2.314 | 2.217 | 1.211 | 19.693 | 0.05051 | 20.645 |
| r8   | 0.628  | 0.907  | −1.338 | 0.065 | −1.338 | 0.907 | 2.245 | 1.224 | 19.112 | 0.05126 | 19.841 |

- Monotone in the mean base > r2 > r4 > r8: YES (5.444 > 1.764 > 0.924 > 0.065).
- Every base ordering above every r2 ordering (min base 4.748 > max r2 2.298): YES.
- Adjacent-tag mean differences vs between-ordering ranges: base→r2 +3.679 (ranges 1.157 / 1.166: step larger than both
  ranges, and the intervals do not overlap); r2→r4 +0.840 (ranges 1.166 / 2.217: step smaller than both ranges; min r2 1.132 <
  max r4 2.314, intervals overlap); r4→r8 +0.858 (ranges 2.217 / 2.245: step smaller than both ranges; min r4 0.097 < max r8
  0.907, intervals overlap). The r8 mean of 0.065 rests on one negative ordering (o2, −1.338): on that run L_test (0.05672
  nats/tok) exceeds the prequential rate of the last two blocks (0.0551, 0.0562), i.e. the fully-trained model's held-out
  loss is higher than its online stream loss. Likewise r4 o2 = 2.314 is one ordering pulling r4 up (o0 0.097, o1 0.361).

### Seed 1, new stream

| tag  | EDL o0 | EDL o1 | EDL o2 | mean  | min   | max   | range | SD    | preq/ex mean | L_test mean (nats/tok) | block-0 bits/ex mean |
|------|-------:|-------:|-------:|------:|------:|------:|------:|------:|-------------:|-----------------------:|---------------------:|
| base | 6.053  | 4.894  | 6.836  | 5.928 | 4.894 | 6.836 | 1.943 | 0.977 | 29.040 | 0.06375 | 31.747 |
| r2   | 0.916  | 3.726  | 3.564  | 2.735 | 0.916 | 3.726 | 2.810 | 1.578 | 24.010 | 0.05868 | 19.957 |
| r4   | 3.135  | 3.591  | 3.778  | 3.501 | 3.135 | 3.778 | 0.643 | 0.331 | 23.427 | 0.05496 | 19.087 |
| r8   | 3.295  | 2.609  | 3.840  | 3.248 | 2.609 | 3.840 | 1.231 | 0.617 | 22.829 | 0.05401 | 18.256 |

- Monotone in the mean base > r2 > r4 > r8: NO. 5.928 > 2.735 holds, then r4 3.501 > r2 2.735 (rise of +0.766), then r8 3.248
  < r4 3.501 (fall of 0.253). Order of means: base > r4 > r8 > r2. (Spearman over the four checkpoints: −0.4; seed 0: −1.0.)
- Every base ordering above every r2 ordering (min base 4.894 > max r2 3.726): YES.
- Adjacent-tag mean differences vs between-ordering ranges: base→r2 +3.192 (ranges 1.943 / 2.810: step larger than both
  ranges, intervals do not overlap); r2→r4 −0.766 (ranges 2.810 / 0.643: the r2 range alone is 3.7× the step; min r2 0.916 <
  max r4 3.778); r4→r8 +0.253 (ranges 0.643 / 1.231: step smaller than both ranges; min r4 3.135 < max r8 3.840). The r2 mean
  of 2.735 is pulled down by one ordering (o0 0.916 vs 3.726 and 3.564).
- Prequential bits per example and block-0 bits per example do fall monotonically with round in both seeds (seed 1: 29.04 >
  24.01 > 23.43 > 22.83 and 31.75 > 19.96 > 19.09 > 18.26); what does not fall in seed 1 is the EDL after subtracting
  stream_tokens × L_test, because L_test itself keeps falling (0.0638 → 0.0587 → 0.0550 → 0.0540 nats/tok).

### Control stream (1 ordering each)

| seed | base EDL | r8 EDL | r8 − base | both ≤ 1.5 | preq/ex base / r8 | L_test base / r8 | block-0 base / r8 |
|-----:|---------:|-------:|----------:|:----------:|------------------:|-----------------:|------------------:|
| 0 | 0.334 | 0.773 | +0.440 | yes | 13.789 / 13.080 | 0.05042 / 0.04611 | 13.002 / 11.551 |
| 1 | 1.574 | 0.714 | −0.860 | NO (base 1.574 > 1.5) | 12.339 / 11.503 | 0.04185 / 0.04194 | 10.772 / 11.007 |

Sign of (r8 − base) flips between seeds (+0.440, −0.860): no consistent order, as expected. Seed 1 base at 1.574 exceeds the
1.5 bits/example ceiling by 0.074 (one ordering, one seed).

## 4. Seed 0 ordering 0 vs the `edl_mock` prior (proposal: 4.81 / 1.73 / 0.34 / 0.15)

| tag | recount s0 o0 | edl_mock | difference |
|-----|--------------:|---------:|-----------:|
| base | 4.748 | 4.81 | −0.062 |
| r2   | 1.132 | 1.73 | −0.598 |
| r4   | 0.097 | 0.34 | −0.243 |
| r8   | 0.628 | 0.15 | +0.478 |

Same checkpoints, same stream (proposal says s0 is `edl_mock`'s pair by md5), same ordering seed 0; the run moved from CPU
(edl_mock, 2 threads) to a T4 with torch 2.11.0+cu128. Base reproduces within 0.06; r2, r4 and r8 differ by 0.24–0.60, which is
of the same size as the between-ordering ranges above, and the r4 < r8 order of the prior is reversed here.

## 5. Discrepancies with the first analysis (`runs/analysis.json`, `runs/analysis.md`)

Compared per run (28 × edl, preq, L_test, L_train_star, block0, secs, seed) and per summary cell (12 × edl list, edl mean/min/max,
preq mean, L_test mean, block-0 mean, n_orderings) at the thresholds 0.005 bits per example and 0.0005 nats per token.

- Discrepancies larger than the thresholds: **none**. Max abs difference per run is 0.0 on every field; every summary mean/min/max
  agrees with the recount to the printed precision. `analysis.md`'s rounded tables (e.g. seed 0 base 4.75 / 5.90 / 5.68, mean
  5.44; seed 1 r2 0.92 / 3.73 / 3.56, mean 2.74; ctrl s1 base 1.57) match the recount.
- Not a discrepancy, for the record: `analysis.md` prints `nan` for the control-stream ratio column, and `analysis.json`'s `ratio`
  is EDL ÷ (block-0 bits − L_test expressed in bits per example of block 0), which I checked arithmetically for one run but did
  not recount in full since it was outside the requested steps. `analysis.md` contains tables only, no verdicts on the
  pre-registered expectations, so there is nothing further to disagree with there.

## 6. Verdict

The first analysis's numbers stand: every per-run and per-cell value in `analysis.json`/`analysis.md` is reproduced from the raw
block rows and final rows to the printed precision, all 28 runs are complete and internally consistent (block sums equal the
final totals, kernel summaries equal the jsonl rows, both shards 14 ok / 0 failed and DONE), and the checkpoint and stream
assignments match the tags and seeds. On the recounted numbers the pre-registered expectations come out as follows. (a) Monotone
fall base > r2 > r4 > r8 in both seeds: holds in seed 0 (5.444 > 1.764 > 0.924 > 0.065), fails in seed 1 (5.928 > 2.735 <
3.501 > 3.248); the only step that holds in both seeds is base → r2, and it is the only step whose ordering intervals do not
overlap. The proposal's bands hold for base in both seeds (3–6), for r2 and r8 in seed 0 only; r4 is outside 0.2–0.8 in both
seeds (0.924, 3.501), and seed 1's r2 (2.735) and r8 (3.248) are outside their bands. (b) Ordering spread below the round steps:
holds only for base → r2 (step 3.7 and 3.2 bits vs ranges 1.2–2.8); for r2 → r4 and r4 → r8 the between-ordering range
(0.64–2.8 bits, SD 0.33–1.58; the proposal expected SD ≤ 0.3 at r4–r8) exceeds the step (0.25–0.86 bits) in both seeds, so
round-by-round differences past r2 are not resolved at 3 orderings and n = 128; this is the proposal's own fallback outcome
("report only base vs r8 and raise to 5 orderings or n = 256 before any round-by-round claim"), and even base vs r8 is clean only
in seed 0 (seed 1: min base 4.894 > max r8 3.840 holds, but the gap is 1.1 bits against ranges of 1.9 and 1.2). (c) Control ≤ 1.5
without consistent order: the sign of r8 − base flips between seeds (+0.44, −0.86), so no consistent order, but seed 1 base is
1.574, above the 1.5 ceiling by 0.07; three of four control values are inside. Two seeds and one 128-example stream per seed
make this "signs of life" at most (CLAUDE.md); the seed-0 o0 numbers reproduce the `edl_mock` base within 0.06 bits but move the
trained-checkpoint points by 0.24–0.60 bits and reverse the r4/r8 order, which is itself a measure of how noisy single-ordering
EDL values are at this scale.
