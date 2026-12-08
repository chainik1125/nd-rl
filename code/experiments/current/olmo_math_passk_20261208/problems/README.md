---
written_on: 2026-12-08
written_by: agent:claude
---

# Problem set

`problems.jsonl` holds 284 competition maths problems with checkable final answers, one per line;
`all.pids` lists their ids in the same order. Both are written by `../build_problems.py`
(`python -I build_problems.py`), which is deterministic: rebuilding gives a byte-identical file
(sha256 `c5c6f3acf8e2415d5075a8f33e06fc173ce55640b4ac3ec41c5940f634d5da9d`).
`build_summary.json` records the input files, their hashes, every exclusion and the counts.
`unselected40.pids` is the sample for the optional stage E: 40 problems drawn at random with seed
20261208, split across sources in proportion (HMMT February 2025 4, November 2025 4, February
2026 5, BeyondAIME 14, SmallMath 13), listed in file order.

## Fields

The sampler (`olmo32/sample.py`) reads only `pid`, `problem` and `answer`; the other fields are for
grading and analysis.

| field | meaning |
|---|---|
| `pid` | stable id, `<source>_<number>` (the number is the dataset's own index) |
| `source` | `hmmt_feb_2025`, `hmmt_nov_2025`, `hmmt_feb_2026`, `beyondaime` or `smallmath_L5` |
| `origin` | dataset id, split and index (for SmallMath also its `stable_id` and source competition) |
| `problem` | the problem text exactly as in the dataset |
| `answer` | the reference answer, as a string (stripped of surrounding spaces) |
| `answer_type` | `integer` if the answer is an integer literal, else `expression` |
| `notes` | how the grader treats an unusual answer, and one known typo |

## Sources

Local copies of the Hugging Face datasets live in `/scratch/cowifornia/nd-rl/olmo_math/benchmarks/`
(each folder has `SOURCE.txt` and parquet and jsonl copies). The dataset revision was not
recorded at download; the jsonl files' hashes below pin what was used.

| source | dataset (split) | rows used | jsonl sha256 (first 16) |
|---|---|---|---|
| `hmmt_feb_2025` | `MathArena/hmmt_feb_2025` (train) | all 30 | `6cbd9d94de756d1d` |
| `hmmt_nov_2025` | `MathArena/hmmt_nov_2025` (train) | all 30 | `2603c7f7d2ca727e` |
| `hmmt_feb_2026` | `MathArena/hmmt_feb_2026` (train) | all 33 | `bf50533cf3d328eb` |
| `beyondaime` | `ByteDance-Seed/BeyondAIME` (test) | 98 of 100 | `d41e4db91681f6b0` |
| `smallmath_L5` | `MathArena/smallmath` (train), level 5 | 93 of 100 | `29d3907ee08d20c0` |

## Exclusions

- **BeyondAIME rows 30 and 80**: flagged by the RL-overlap scan
  (`/scratch/cowifornia/nd-rl/olmo_math/analysis/rl_overlap_flagged.csv`, sha256 first 16
  `f26a6c76481073c7`), which flags a problem when at least half of its word 8-grams occur in the
  Dolci-Think-RL maths prompts. Row 80 appears verbatim with the same answer (189548); row 30 is the
  same icosahedron edge-colouring problem with a different answer in the RL data (224 here, 35
  there). No HMMT or SmallMath problem is flagged.
- **SmallMath level 5, 7 problems from HMMT February 2026** (the dataset's `source_competition` and
  `stable_id`): problem_idx 37, 39, 48, 56, 57 (listed as "HMMT February 2026") and 165, 179
  (listed as "Harvard-MIT Mathematics Tournament February 2026", the guts and team rounds). They
  would duplicate or sit next to the HMMT February 2026 set; problem 39 is the same problem as
  `hmmt_feb_2026_09`. No level-5 problem comes from AIME 2026. Three come from the Washington
  "WAIME 2026", a different competition, and stay.
- **Duplicates across sources**: none left after the exclusions above (checked as identical
  normalised text and as sharing at least half of the shorter problem's word 8-grams).

## Counts

| source | integer | expression | total |
|---|---|---|---|
| HMMT February 2025 | 14 | 16 | 30 |
| HMMT November 2025 | 21 | 9 | 30 |
| HMMT February 2026 | 16 | 17 | 33 |
| BeyondAIME | 98 | 0 | 98 |
| SmallMath level 5 | 93 | 0 | 93 |
| **all** | **242** | **42** | **284** |

The estimates before the build were HMMT 93, BeyondAIME about 98 to 99 and SmallMath level 5
about 95; SmallMath ends at 93 because seven of its level-5 problems (not five) come from HMMT
February 2026.

Of the 242 integer answers, 84 are below 100 in absolute value and 12 below 10 (guessable by a
model that does not solve the problem); the longest has 20 digits. Two answers repeat a number
printed in the problem: `beyondaime_027` (128) and `beyondaime_063` (4050).

## Notes on individual problems

- `hmmt_feb_2025_10`: two values; graded as an unordered set.
- `hmmt_feb_2025_17` (`2^{25} \cdot 26!`), `hmmt_feb_2026_09` (`50(1 - \frac{1}{2^{101} - 1})`),
  `hmmt_feb_2026_31` (`3^{2025}`): very large or very precise exact values, compared exactly.
- `hmmt_nov_2025_18` (`8.5`): decimal reference, graded as the exact fraction 17/2.
- `hmmt_feb_2026_27` (`74^\circ`): an angle in degrees; the degree sign is optional.
- `hmmt_nov_2025_01`: the problem text has the typo `\overlien{BC}`, kept verbatim.

Every reference answer grades as correct against itself under the primary grade (boxed and on an
"Answer:" line) and under the RL grade: `python grade_math.py --selftest` reports 0 failures.
