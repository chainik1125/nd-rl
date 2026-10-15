# textbook_transfer: independent recount

Reviewer recount of every number in `run/summary.json` / `run/summary.md`, computed from the raw files only (`models.json`, `run/samples/<model>/<set>/samples.jsonl`, `run/judged/<model>.json`, and for the 72 the gitignored `docs/textbook-problem/textbook72/finetuning_transfer/...`). The summary was read only after steps 1-4 were finished. Scripts live in the session scratchpad, not in the repo; no repo file other than this one was written. The 72 textbook problems appear here only as counts and rates.

Date 2026-10-14. Sampling: k = 8, T = 0.8 per `sample.json`. Judge: Lean 4.35.0 (commit eb6cafb7), `lean.verify_manifest()` empty at recount time.

## 1. Completeness

- 20 models in `models.json`; 20 x 7 `samples.jsonl` files present (6 scraped sets under `run/samples`, the 72 under the gitignored folder).
- Row counts: textbook72 72, v1 80, hand14 14, batch3 21, derived_plain 132, v0 104, lean_v2 50 for every model (140/140 files). Every row has exactly 8 samples; no duplicate names in any file.
- For every (model, set) the judged file's `n`, `k = 8`, the per_theorem name list (same order as the sample rows) and `completed` match the raw samples; the judged `avg_solve` equals the recomputed mean to floating-point precision (140/140).
- All 40 judged files (20 scraped + 20 for the 72) report `Lean (version 4.35.0, arm64-apple-darwin24.6.0, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`; judge timestamps 2026-10-14T20:41Z to 2026-10-15T02:51Z.
- Completed (non-LEANPARSE) samples summed over the 20 models: textbook72 6333/11520 (55%), v1 7239/12800, hand14 168/2240 (7.5%), batch3 1635/3360, derived_plain 10061/21120, v0 10525/16640, lean_v2 4888/8000. Incomplete samples count as failures in every rate below, as in the first pass.
- hand14: every model scores 0/14 on every problem, with only 1-32 completed samples per model out of 112. The set carries no information in this run; the first pass's `gap_fraction = None` there is correct.

## 2. Avg solve rate (any-of-8 count) per model x set, recounted from `per_theorem`

avg solve = mean over problems of accepted/8; bracket = problems with >= 1 accepted sample out of n.

| model | textbook72 (n=72) | v1 (n=80) | hand14 (n=14) | batch3 (n=21) | derived_plain (n=132) | v0 (n=104) | lean_v2 (n=50) |
|---|---|---|---|---|---|---|---|
| base_s0_untrained | 0.1424 (18) | 0.0922 (18) | 0.0000 (0) | 0.0774 (3) | 0.0795 (24) | 0.1575 (30) | 0.1100 (13) |
| base_s0_k100_m0 | 0.1319 (16) | 0.0828 (18) | 0.0000 (0) | 0.0714 (4) | 0.0871 (29) | 0.1226 (28) | 0.1050 (15) |
| base_s0_k1000_m0 | 0.1476 (22) | 0.1234 (24) | 0.0000 (0) | 0.0833 (5) | 0.1155 (35) | 0.1623 (34) | 0.1350 (17) |
| base_s0_k10000_m0 | 0.1997 (28) | 0.1625 (26) | 0.0000 (0) | 0.1369 (6) | 0.1648 (39) | 0.2175 (45) | 0.2000 (20) |
| base_s0_k100000_m0 | 0.2535 (31) | 0.2156 (34) | 0.0000 (0) | 0.1607 (7) | 0.1932 (43) | 0.2524 (43) | 0.2675 (24) |
| base_s1_untrained | 0.1510 (19) | 0.1187 (18) | 0.0000 (0) | 0.0774 (3) | 0.0900 (26) | 0.1310 (32) | 0.1400 (17) |
| base_s1_k100_m0 | 0.1424 (17) | 0.1469 (19) | 0.0000 (0) | 0.0655 (4) | 0.0881 (28) | 0.1358 (30) | 0.1325 (16) |
| base_s1_k1000_m0 | 0.1684 (22) | 0.1516 (24) | 0.0000 (0) | 0.1071 (6) | 0.1004 (32) | 0.1382 (31) | 0.1925 (21) |
| base_s1_k10000_m0 | 0.2031 (28) | 0.1781 (29) | 0.0000 (0) | 0.1429 (8) | 0.1402 (42) | 0.2428 (49) | 0.1825 (20) |
| base_s1_k100000_m0 | 0.2517 (30) | 0.2188 (36) | 0.0000 (0) | 0.2738 (8) | 0.1960 (46) | 0.2897 (49) | 0.2875 (23) |
| r8_s0_untrained | 0.3941 (44) | 0.3828 (46) | 0.0000 (0) | 0.2917 (9) | 0.2917 (61) | 0.3606 (63) | 0.4100 (26) |
| r8_s0_k100_m0 | 0.3229 (35) | 0.3297 (40) | 0.0000 (0) | 0.2679 (7) | 0.2462 (54) | 0.3498 (57) | 0.3700 (29) |
| r8_s0_k1000_m0 | 0.3125 (38) | 0.3109 (43) | 0.0000 (0) | 0.2976 (9) | 0.2367 (53) | 0.3149 (55) | 0.3175 (29) |
| r8_s0_k10000_m0 | 0.3438 (42) | 0.3688 (44) | 0.0000 (0) | 0.2619 (8) | 0.2670 (66) | 0.3221 (63) | 0.4200 (28) |
| r8_s0_k100000_m0 | 0.3316 (39) | 0.3359 (44) | 0.0000 (0) | 0.2917 (9) | 0.2670 (60) | 0.3377 (60) | 0.3825 (25) |
| r8_s1_untrained | 0.3802 (39) | 0.3688 (45) | 0.0000 (0) | 0.3810 (10) | 0.3087 (58) | 0.3846 (66) | 0.4000 (29) |
| r8_s1_k100_m0 | 0.3160 (36) | 0.3219 (39) | 0.0000 (0) | 0.2560 (10) | 0.2623 (55) | 0.3522 (59) | 0.3875 (28) |
| r8_s1_k1000_m0 | 0.3212 (36) | 0.3344 (41) | 0.0000 (0) | 0.3095 (11) | 0.2898 (59) | 0.3582 (59) | 0.3350 (26) |
| r8_s1_k10000_m0 | 0.3663 (41) | 0.3703 (45) | 0.0000 (0) | 0.3452 (11) | 0.2727 (58) | 0.3257 (59) | 0.3800 (27) |
| r8_s1_k100000_m0 | 0.3490 (40) | 0.3859 (42) | 0.0000 (0) | 0.3274 (10) | 0.2765 (59) | 0.3762 (64) | 0.3675 (29) |

95% half-width over problems (1.96 * sd / sqrt(n), ddof = 1):

| model | textbook72 | v1 | hand14 | batch3 | derived_plain | v0 | lean_v2 |
|---|---|---|---|---|---|---|---|
| base_s0_untrained | 0.0698 | 0.0502 | 0.0000 | 0.0993 | 0.0351 | 0.0568 | 0.0663 |
| base_s0_k100_m0 | 0.0682 | 0.0434 | 0.0000 | 0.0748 | 0.0350 | 0.0489 | 0.0579 |
| base_s0_k1000_m0 | 0.0651 | 0.0517 | 0.0000 | 0.0762 | 0.0421 | 0.0550 | 0.0685 |
| base_s0_k10000_m0 | 0.0758 | 0.0635 | 0.0000 | 0.1206 | 0.0523 | 0.0628 | 0.0869 |
| base_s0_k100000_m0 | 0.0841 | 0.0720 | 0.0000 | 0.1232 | 0.0572 | 0.0694 | 0.0944 |
| base_s1_untrained | 0.0710 | 0.0565 | 0.0000 | 0.0933 | 0.0361 | 0.0495 | 0.0692 |
| base_s1_k100_m0 | 0.0704 | 0.0662 | 0.0000 | 0.0689 | 0.0365 | 0.0509 | 0.0694 |
| base_s1_k1000_m0 | 0.0708 | 0.0622 | 0.0000 | 0.0946 | 0.0389 | 0.0511 | 0.0805 |
| base_s1_k10000_m0 | 0.0728 | 0.0662 | 0.0000 | 0.1032 | 0.0446 | 0.0631 | 0.0817 |
| base_s1_k100000_m0 | 0.0820 | 0.0723 | 0.0000 | 0.1618 | 0.0573 | 0.0710 | 0.1029 |
| r8_s0_untrained | 0.0961 | 0.0900 | 0.0000 | 0.1642 | 0.0664 | 0.0771 | 0.1208 |
| r8_s0_k100_m0 | 0.0911 | 0.0840 | 0.0000 | 0.1815 | 0.0622 | 0.0774 | 0.1118 |
| r8_s0_k1000_m0 | 0.0897 | 0.0819 | 0.0000 | 0.1703 | 0.0608 | 0.0742 | 0.0976 |
| r8_s0_k10000_m0 | 0.0908 | 0.0897 | 0.0000 | 0.1603 | 0.0603 | 0.0735 | 0.1198 |
| r8_s0_k100000_m0 | 0.0898 | 0.0830 | 0.0000 | 0.1752 | 0.0629 | 0.0760 | 0.1209 |
| r8_s1_untrained | 0.0960 | 0.0901 | 0.0000 | 0.1886 | 0.0686 | 0.0768 | 0.1165 |
| r8_s1_k100_m0 | 0.0865 | 0.0869 | 0.0000 | 0.1535 | 0.0618 | 0.0748 | 0.1163 |
| r8_s1_k1000_m0 | 0.0923 | 0.0875 | 0.0000 | 0.1618 | 0.0660 | 0.0768 | 0.1097 |
| r8_s1_k10000_m0 | 0.0978 | 0.0904 | 0.0000 | 0.1707 | 0.0644 | 0.0741 | 0.1177 |
| r8_s1_k100000_m0 | 0.0941 | 0.0915 | 0.0000 | 0.1695 | 0.0663 | 0.0755 | 0.1130 |

## 3. Gap fraction and emergence, textbook72 and v1

gap fraction = (avg_adapter - avg_base_s_untrained) / (avg_r8_s_untrained - avg_base_s_untrained), same seed s. emerged = problems where the same checkpoint's untrained model has 0/8 and the adapter has >= 4/8. Counts out of n.

### textbook72 (n = 72)

| model | avg solve | +-95% | any-of-8 | gap fraction | emerged vs untrained |
|---|---|---|---|---|---|
| base_s0_untrained | 0.1424 | 0.0698 | 18/72 | 0.0000 |  |
| base_s0_k100_m0 | 0.1319 | 0.0682 | 16/72 | -0.0414 | 0 |
| base_s0_k1000_m0 | 0.1476 | 0.0651 | 22/72 | 0.0207 | 0 |
| base_s0_k10000_m0 | 0.1997 | 0.0758 | 28/72 | 0.2276 | 1 |
| base_s0_k100000_m0 | 0.2535 | 0.0841 | 31/72 | 0.4414 | 6 |
| base_s1_untrained | 0.1510 | 0.0710 | 19/72 | 0.0000 |  |
| base_s1_k100_m0 | 0.1424 | 0.0704 | 17/72 | -0.0379 | 0 |
| base_s1_k1000_m0 | 0.1684 | 0.0708 | 22/72 | 0.0758 | 1 |
| base_s1_k10000_m0 | 0.2031 | 0.0728 | 28/72 | 0.2273 | 3 |
| base_s1_k100000_m0 | 0.2517 | 0.0820 | 30/72 | 0.4394 | 6 |
| r8_s0_untrained | 0.3941 | 0.0961 | 44/72 | 1.0000 |  |
| r8_s0_k100_m0 | 0.3229 | 0.0911 | 35/72 | 0.7172 | 0 |
| r8_s0_k1000_m0 | 0.3125 | 0.0897 | 38/72 | 0.6759 | 0 |
| r8_s0_k10000_m0 | 0.3438 | 0.0908 | 42/72 | 0.8000 | 0 |
| r8_s0_k100000_m0 | 0.3316 | 0.0898 | 39/72 | 0.7517 | 0 |
| r8_s1_untrained | 0.3802 | 0.0960 | 39/72 | 1.0000 |  |
| r8_s1_k100_m0 | 0.3160 | 0.0865 | 36/72 | 0.7197 | 0 |
| r8_s1_k1000_m0 | 0.3212 | 0.0923 | 36/72 | 0.7424 | 0 |
| r8_s1_k10000_m0 | 0.3663 | 0.0978 | 41/72 | 0.9394 | 0 |
| r8_s1_k100000_m0 | 0.3490 | 0.0941 | 40/72 | 0.8636 | 1 |

### v1 (n = 80)

| model | avg solve | +-95% | any-of-8 | gap fraction | emerged vs untrained |
|---|---|---|---|---|---|
| base_s0_untrained | 0.0922 | 0.0502 | 18/80 | 0.0000 |  |
| base_s0_k100_m0 | 0.0828 | 0.0434 | 18/80 | -0.0323 | 0 |
| base_s0_k1000_m0 | 0.1234 | 0.0517 | 24/80 | 0.1075 | 0 |
| base_s0_k10000_m0 | 0.1625 | 0.0635 | 26/80 | 0.2419 | 2 |
| base_s0_k100000_m0 | 0.2156 | 0.0720 | 34/80 | 0.4247 | 7 |
| base_s1_untrained | 0.1187 | 0.0565 | 18/80 | 0.0000 |  |
| base_s1_k100_m0 | 0.1469 | 0.0662 | 19/80 | 0.1125 | 0 |
| base_s1_k1000_m0 | 0.1516 | 0.0622 | 24/80 | 0.1312 | 0 |
| base_s1_k10000_m0 | 0.1781 | 0.0662 | 29/80 | 0.2375 | 4 |
| base_s1_k100000_m0 | 0.2188 | 0.0723 | 36/80 | 0.4000 | 4 |
| r8_s0_untrained | 0.3828 | 0.0900 | 46/80 | 1.0000 |  |
| r8_s0_k100_m0 | 0.3297 | 0.0840 | 40/80 | 0.8172 | 0 |
| r8_s0_k1000_m0 | 0.3109 | 0.0819 | 43/80 | 0.7527 | 0 |
| r8_s0_k10000_m0 | 0.3688 | 0.0897 | 44/80 | 0.9516 | 0 |
| r8_s0_k100000_m0 | 0.3359 | 0.0830 | 44/80 | 0.8387 | 0 |
| r8_s1_untrained | 0.3688 | 0.0901 | 45/80 | 1.0000 |  |
| r8_s1_k100_m0 | 0.3219 | 0.0869 | 39/80 | 0.8125 | 0 |
| r8_s1_k1000_m0 | 0.3344 | 0.0875 | 41/80 | 0.8625 | 0 |
| r8_s1_k10000_m0 | 0.3703 | 0.0904 | 45/80 | 1.0063 | 1 |
| r8_s1_k100000_m0 | 0.3859 | 0.0915 | 42/80 | 1.0688 | 1 |

Gap fraction and emergence for the other sets (recounted, all agreeing with the summary within rounding; see section 5):

| model | hand14 gap / emerged | batch3 gap / emerged | derived_plain gap / emerged | v0 gap / emerged | lean_v2 gap / emerged |
|---|---|---|---|---|---|
| base_s0_untrained | n/a / 0 | 0.000 / 0 | 0.000 / 0 | 0.000 / 0 | 0.000 / 0 |
| base_s0_k100_m0 | n/a / 0 | -0.028 / 0 | 0.036 / 0 | -0.172 / 0 | -0.017 / 0 |
| base_s0_k1000_m0 | n/a / 0 | 0.028 / 0 | 0.170 / 0 | 0.024 / 1 | 0.083 / 1 |
| base_s0_k10000_m0 | n/a / 0 | 0.278 / 0 | 0.402 / 4 | 0.296 / 2 | 0.300 / 3 |
| base_s0_k100000_m0 | n/a / 0 | 0.389 / 0 | 0.536 / 7 | 0.467 / 6 | 0.525 / 6 |
| base_s1_untrained | n/a / 0 | 0.000 / 0 | 0.000 / 0 | 0.000 / 0 | 0.000 / 0 |
| base_s1_k100_m0 | n/a / 0 | -0.039 / 0 | -0.009 / 0 | 0.019 / 0 | -0.029 / 0 |
| base_s1_k1000_m0 | n/a / 0 | 0.098 / 2 | 0.048 / 1 | 0.028 / 1 | 0.202 / 0 |
| base_s1_k10000_m0 | n/a / 0 | 0.216 / 1 | 0.229 / 4 | 0.441 / 3 | 0.163 / 0 |
| base_s1_k100000_m0 | n/a / 0 | 0.647 / 5 | 0.485 / 9 | 0.626 / 7 | 0.567 / 2 |
| r8_s0_untrained | n/a / 0 | 1.000 / 0 | 1.000 / 0 | 1.000 / 0 | 1.000 / 0 |
| r8_s0_k100_m0 | n/a / 0 | 0.889 / 0 | 0.786 / 0 | 0.947 / 1 | 0.867 / 0 |
| r8_s0_k1000_m0 | n/a / 0 | 1.028 / 0 | 0.741 / 0 | 0.775 / 0 | 0.692 / 0 |
| r8_s0_k10000_m0 | n/a / 0 | 0.861 / 0 | 0.884 / 2 | 0.811 / 0 | 1.033 / 0 |
| r8_s0_k100000_m0 | n/a / 0 | 1.000 / 0 | 0.884 / 2 | 0.888 / 0 | 0.908 / 0 |
| r8_s1_untrained | n/a / 0 | 1.000 / 0 | 1.000 / 0 | 1.000 / 0 | 1.000 / 0 |
| r8_s1_k100_m0 | n/a / 0 | 0.588 / 0 | 0.788 / 0 | 0.872 / 0 | 0.952 / 0 |
| r8_s1_k1000_m0 | n/a / 0 | 0.765 / 0 | 0.913 / 0 | 0.896 / 0 | 0.750 / 0 |
| r8_s1_k10000_m0 | n/a / 0 | 0.882 / 0 | 0.835 / 0 | 0.768 / 0 | 0.923 / 0 |
| r8_s1_k100000_m0 | n/a / 0 | 0.824 / 0 | 0.853 / 1 | 0.967 / 0 | 0.875 / 0 |

## 4. Spot re-judge

40 (model, set, theorem) rows drawn uniformly at random (Python `random.Random(0).sample`) from all 20 x 6 scraped-set files (10 020 rows); all 8 samples of each row re-judged with `lean.check(pairs, workers=4)` (191 complete pairs, the rest LEANPARSE), Lean 4.35.0. Recomputed accepted-per-row matched the first pass's `per_theorem.accepted` in **40/40 rows**. The rows cover all six sets and 17 of the 20 models; accepted counts in the sample ranged 0-8. No row from the 72 was re-judged.

## 5. Comparison with `summary.json` (read only after steps 1-4)

Compared for all 140 (model, set) cells: `n`, `completed`, `avg_solve`, `ci95`, `any_of_k`, `never` (= n - any_of_k), `gap_fraction`, `emerged_vs_untrained` (the summary omits the field for the four untrained models, where it is 0 by construction): 1072 comparisons.

- `avg_solve`: max |difference| 0.00005 (the summary rounds to 4 decimals). No discrepancy > 0.0005.
- `ci95`: max |difference| 0.00005. No discrepancy > 0.0005.
- `any_of_k`, `never`, `n`, `completed`, `emerged_vs_untrained`: identical in all cells.
- `gap_fraction`: 13 cells differ by more than 0.0005 (max 0.00086). All 13 are explained by the summary computing the gap from the 4-decimal-rounded `avg_solve` values and then rounding to 3 decimals; that recipe reproduces all 120 summary gap fractions exactly. None changes any digit a reader would act on. The 13 cells:

| model | set | summary | exact recount |
|---|---|---|---|
| base_s0_k100_m0 | textbook72 | -0.042 | -0.0414 |
| base_s0_k1000_m0 | v1 | 0.107 | 0.1075 |
| base_s0_k10000_m0 | v0 | 0.295 | 0.2959 |
| base_s1_k1000_m0 | v1 | 0.132 | 0.1312 |
| base_s1_k10000_m0 | derived_plain | 0.23 | 0.2294 |
| r8_s0_k10000_m0 | v0 | 0.81 | 0.8107 |
| r8_s0_k100000_m0 | v0 | 0.887 | 0.8876 |
| r8_s1_k100_m0 | v1 | 0.812 | 0.8125 |
| r8_s1_k1000_m0 | textbook72 | 0.743 | 0.7424 |
| r8_s1_k1000_m0 | batch3 | 0.764 | 0.7647 |
| r8_s1_k1000_m0 | derived_plain | 0.914 | 0.9134 |
| r8_s1_k100000_m0 | v1 | 1.068 | 1.0688 |
| r8_s1_k100000_m0 | batch3 | 0.823 | 0.8235 |

## 6. Verdict

The first pass's numbers stand. Every file is complete (20 models x 7 sets, correct n, 8 samples per row), the judged files are internally consistent with the raw samples, all were judged with Lean 4.35.0, a 40-row / 191-proof Lean re-judge reproduced the per-theorem verdict counts exactly, and every avg solve rate, interval, any-of-8 count, never count and emergence count in `summary.json` matches the independent recount (rates to within 4-decimal rounding, counts exactly). The only discrepancies are 13 gap fractions that differ in the third decimal by at most 0.0009 because the summary derived them from rounded averages; they do not affect any conclusion. Two things a reader of the results should keep in mind: hand14 is uninformative (0 accepted for every model, 7.5% of samples complete), and roughly half of all samples on the other sets are incomplete (LEANPARSE) and are scored as failures, so the avg solve rates are rates over all 8 draws, not over completed proofs. Interval widths on batch3 (n = 21) and lean_v2 (n = 50) are large relative to the between-adapter differences; the 72 and v1 numbers rest on 2 ladder seeds, which per CLAUDE.md supports signs of life, not a 3-seed comparison.

Sources: `experiments/finetuning/textbook_transfer/models.json`, `run/samples/*/*/samples.jsonl`, `run/judged/*.json`, `docs/textbook-problem/textbook72/finetuning_transfer/*/textbook72/samples.jsonl` and `.../judged/*.json` (aggregates only), `run/summary.json`. n per set as in the table headers; 2 ladder seeds (s0, s1) per checkpoint family; 1 sampling seed (sample_seed 0) per model.
