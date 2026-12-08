---
written_on: 2026-12-08
written_by: agent:claude
---

# What did RL add to Olmo 3.1 Think 32B on maths? Readings fixed in advance

Written 2026-12-08, before any pod exists and before any sampling for this experiment. Revised the
same day after an independent audit of the plan and the code, still before any sampling (the
changes are listed at the end; no amendment is needed because nothing has been run). Code: branch
`leon/olmo-elicitation` (base commit `b3ca878`), folder
`code/experiments/current/olmo_math_passk_20261208/`. Amendments go at the end, each dated and
written before the data it changes.

## Question

Ai2 trained Olmo 3.1 Think 32B with a reinforcement-learning (RL) stage after its supervised and
preference training. On maths problems with checkable answers, did RL let the model solve problems
it could not solve before, or did it make rare correct answers common? Yue et al. (arXiv
2504.13837) argue the second: RL raises the chance of a correct answer in one try (pass@1) but adds
little to what the model can reach in many tries. A colleague's instruction-following curve for
this model showed pass@1 and pass@8 rising together. We want the same picture on verifiable maths:
pass@k at k = 1, 2, 4, 8 and 16 along the RL run, on a small set of problems that RL improves a
lot, and a direct test of whether the pre-RL model could already reach those problems.

## Models and checkpoints

- **Pre-RL model**: `allenai/Olmo-3-32B-Think-DPO`, the model RL started from (step 0).
- **RL checkpoints**: the `step_N` revisions of `allenai/Olmo-3.1-32B-Think`. The final model is
  step 2,300. The curves use steps 100, 500, 750, 1,100, 1,600 and 2,300.

## Problems

284 competition problems with exact answers (`problems/problems.jsonl`; details, file hashes and
every exclusion in `problems/README.md`): HMMT 93, BeyondAIME 98, SmallMath level 5 93; 242 with
integer answers and 42 with other exact answers.

| source | problems | integer answers | other exact answers |
|---|---|---|---|
| HMMT February 2025 (MathArena) | 30 | 14 | 16 |
| HMMT November 2025 (MathArena) | 30 | 21 | 9 |
| HMMT February 2026 (MathArena) | 33 | 16 | 17 |
| BeyondAIME (ByteDance Seed) | 98 | 98 | 0 |
| SmallMath level 5 (MathArena) | 93 | 93 | 0 |
| all | 284 | 242 | 42 |

**Exclusions.** BeyondAIME rows 30 and 80, which an 8-word overlap scan found in the RL training
prompts (row 80 word for word with the same answer; row 30 the same problem with another answer).
Seven SmallMath level-5 problems taken from HMMT February 2026 (one is the same problem as
`hmmt_feb_2026_09`); none of level 5 comes from AIME 2026. No duplicates remain across sources.

**Why these sets.** They are recent, hard and have one exact answer each, so a grader can check
them without reading the work. HMMT gives hard problems with varied answer forms (fractions,
radicals, π, a pair of roots); BeyondAIME gives hard problems rewritten to differ from public ones;
SmallMath level 5 gives 2026 problems from many competitions at a middle-to-hard level, where a
model that sometimes succeeds is likely.

**Known weaknesses.**

- *Token cap and unfinished answers.* Each response is cut at 32,768 tokens, the RL run's own
  limit. The audit found that the pre-RL model's failures on high-gain problems are mostly
  unfinished answers: cut at the cap, or a "premature stop", where the model ends its response
  mid-sentence without stating an answer (43 of 960 pre-RL draws against 1 of 480 for the final
  model in the audit's sample). See "Unfinished draws" below.
- *Guessable answers.* 84 of the 242 integer answers are below 100 in absolute value (12 below
  10). Two answers repeat a number printed in the problem: `beyondaime_027` (128) and
  `beyondaime_063` (4050). A model can land on such an answer without solving the problem; reading
  R4 checks the successes that matter.
- *Possible exposure.* HMMT February 2025 was public during the window in which the model's
  mid-training data was crawled, so those 30 problems may have been seen in training.
- *Small published gains.* Ai2 reports modest maths gains from RL for this model (AIME 2025 70.7
  to 78.1, OMEGA 45.2 to 53.4), so few problems may show a large gain; the selection rule has a
  lower fallback bar for that case.
- *Answer format.* The primary grade only reads an answer stated after the thinking, in a box or
  on an "Answer:" line. RL rewarded boxed answers, so the final model may follow that format more
  often than the pre-RL model. We report where each model's answers were found and repeat the
  curves on the RL grade.

## Sampling

All draws use the colleague's sampler (`olmo32/sample.py`, nd-takehome commit 8e744a89) with Ai2's
RL settings: the `olmo_thinker` chat template with the bare problem as the user turn and the
assistant turn opened with `<think>`; temperature 1.0; top-p 1.0; at most 32,768 new tokens; no
stop strings (stop at end of text only); bf16 weights; vLLM. Each job has its own seed, recorded in
the job log. A response is the thinking, `</think>`, then the stated answer. (Optional stage F
alone uses temperature 0.6 and top-p 0.95; the pinned sampler fixes 1.0 and 1.0, so that stage
needs the job to set them.)

## Grades

Each response gets two grades (`grade_math.py`):

- **Primary: the stated final answer.** Take the text after the last `</think>` (no `</think>`:
  not credited). In it, the last `\boxed{...}`, else the last line with an explicit "Answer:" or
  "final answer is" followed by a value (later such lines without a value are ignored); nothing
  else is read. Integer answers are compared exactly as whole numbers (also accepting an
  expression that equals the integer exactly, such as 140/2, digits grouped by commas or spaces,
  a trailing `\pmod{1000}`, and a trailing one-letter unit). Other answers are compared by exact
  symbolic equivalence (sympy): decimals and repeating decimals become exact fractions, a pair of
  values is matched in either order (also in set braces or separated by `\quad`), and the degree
  sign is optional. Several values, or several assignments such as `x = 102, y = 103`, against a
  single-value reference are wrong. Where sympy cannot decide, a 100-digit numerical check must
  agree to 1e-50; two different rationals are never credited, however close. A parse failure or
  time-out counts as not credited and is recorded.
- **Sensitivity: the RL reward.** Ai2's maths verifier as their RL run applied it, on the whole
  response including the thinking (the colleague's `grade_rl`, pinned by file hash). It credits an
  answer that appears only in the thinking.

The primary grade is used for every selection step and every reading; the RL grade is reported
beside it.

**Validation.** Every reference answer grades as correct against itself under both grades
(self-test, 0 failures of 284). An independent auditor ran the primary grade on 1,440 real AIME
responses from the colleague's earlier run of these models: 0 disagreements with his grades and
0 false positives. Known false negatives, left as they are because accepting them could credit
wrong answers: an answer stated only inside the thinking; an answer stated without a box and
without an answer phrase; a value split over several boxes when the reference is one value; a
unit with an exponent after a one-letter unit (`5\text{ m}^2`); a repeating decimal written with
dots rather than `\overline`.

## Unfinished draws

Every graded draw records `cut` (stopped at the 32,768-token cap) and `truncated`: cut, or
finished without a stated answer that the primary grade could extract (a missing `</think>`
included). For each model we report the shares of draws cut at the cap, stopped prematurely
(finished, no stated answer) and finished with a stated answer.

A curated problem is **finishing-limited** if at least 8 of the pre-RL model's 16 stage-C draws
are truncated. Every R3 and R4 count is reported for all curated problems and split by
finishing-limited or not. On a finishing-limited problem, an RL gain means "RL taught the model to
finish within the limit". That is a different thing from solving a problem it could not solve.

## Stages

Draws in each stage are fresh: no stage reuses another's draws. A draw's stage is read from its
job name, `<stage>[p<part>]_<checkpoint>` as the pod scripts write it (`A`, `B`, `C`, `D<round>`,
`E`, `F`; smoke tests `T<n>` are never analysed); the analysis refuses a file passed as the wrong
stage.

- **Stage A (screen).** All 284 problems, 4 draws each from the pre-RL and the final model (2,272
  draws).
- **Candidates.** The 60 problems with the largest (final-model successes minus pre-RL successes)
  out of 4, requiring a difference of at least 2. Ties: the lower share of the pre-RL model's draws
  that are truncated first, then a random order with seed 20261208 (`select_curated.py --step
  candidates`).
- **Stage B (confirm).** 8 more draws per model on the 60 candidates (960 draws), 12 per model
  with stage A.
- **Curated set.** Up to 30 candidates whose final-model success rate minus pre-RL rate over the
  12 draws is at least 0.40, largest first, same tie-breaks. If fewer than 15 qualify, the bar
  drops to 0.30 and the results say so (`select_curated.py --step curated`).
- **Stage C (curves).** Exactly 16 fresh draws per curated problem at each of the 7 checkpoints
  (pre-RL, 100, 500, 750, 1,100, 1,600, 2,300): at most 3,360 draws.
- **Stage D (pre-RL reach).** Pre-RL model only. Its successes are read (R4) in draw order until
  two are sound.
  - A curated problem with 0 or 1 successes in its 16 stage-C draws enters stage D directly. A
    problem with 2 or more still has its deciding successes read, and enters stage D if fewer
    than 2 are sound.
  - Draws come in rounds of 32 (32, 32, 32, then 16: at most 112 more, 128 fresh draws in all
    with stage C). A problem stops after the round in which its fresh successes, not counting any
    the readers rejected, reach 4, so that rejections do not leave it short.
  - After the read, any problem with fewer than 2 sound successes and fewer than 128 fresh draws
    gets more rounds before it is classified. No problem is classified "not reached" with fewer
    than 128 fresh draws. At most 3,360 draws.
  - `analyze.py stage-d --next` writes each round's list from the draws so far and the reader
    labels, and lists the successes to read next.
- **Optional stage E (unselected curve).** 40 of the 284 problems drawn at random with seed
  20261208, split across sources in proportion (`problems/unselected40.pids`: HMMT February 2025
  4, November 2025 4, February 2026 5, BeyondAIME 14, SmallMath 13), 8 fresh draws at each of the
  7 checkpoints (2,240 draws). Run only if stage A's overall paired pass@1 gain is at least 5
  points.
- **Optional stage F (evaluation settings).** The curated set at Ai2's evaluation settings
  (temperature 0.6, top-p 0.95) for the pre-RL and the final model, 16 draws each (at most 960
  draws), to see how much of the gain is specific to sampling at temperature 1.0 (premature stops
  are a sampling accident that a lower temperature may remove). Descriptive only.
- **Order and money.** E comes before F. Each optional stage runs only if the projected total
  spend including it stays at or below $280.

## Fixed analysis

`analyze.py`; pass@k is the unbiased estimate from n draws with c successes,
1 - C(n-c, k) / C(n, k), per problem, averaged over problems; it is never computed for k above n.
Intervals are 95 % percentile intervals from 10,000 bootstrap resamples of problems (seed
20261208). Missing problems, wrong draw counts, unparsable lines and files of the wrong stage stop
the analysis with an error. Grader time-outs and worker deaths are counted per model, and a
difference of more than 1 point between two models' rates prints a warning.

- **Benchmark level (stage A only).** pass@1 and pass@4 of the pre-RL and the final model per
  source and overall, from exactly 4 + 4 draws on every problem; the paired difference (final
  minus pre-RL) with its interval; how each model's draws ended; mean tokens. A pooled stage A + B
  line may be shown only as a secondary line labelled as biased by design: stage B adds draws only
  to stage-A winners, which pulls a pooled estimate down (about 2 points in the audit's
  simulation).
- **Curated set (stage C).** pass@1, 2, 4, 8 and 16 at each checkpoint with intervals; the
  equal-k difference, final minus pre-RL, at each k with paired intervals; the gap pass@16 minus
  pass@1 at each checkpoint, described only; how the draws ended and mean tokens per checkpoint.
  Repeated on the RL grade, on the integer-answer problems, and split by finishing-limited. One
  figure (`fig_passk.py`): pass@k against RL step with intervals, and the equal-k gain.
- **Stage D.** Per curated problem: fresh draws, successes, successes read sound or rejected,
  position of the first success and of the second sound one, share truncated and share cut.
- **Stage E.** pass@1, 2, 4 and 8 per checkpoint (exactly 8 draws), the gap pass@8 minus pass@1
  per checkpoint and its paired change from pre-RL to final.
- **Stage F.** pass@k at both settings for the pre-RL and the final model, the equal-k gain at
  each, and how draws ended.

## Readings fixed in advance

- **R1 (benchmark level).** "RL improves this set" if the paired pass@1 difference, final minus
  pre-RL, over the 284 problems in stage A has a 95 % interval above 0. The size is reported either
  way.
- **R2 (described, no verdict).** On a set chosen for a large pass@1 gain, the gap pass@16 minus
  pass@1 must shrink almost whatever RL did, because pass@16 cannot pass 100 % (the audit's
  simulation: it shrank in 97.7 % of runs). So we draw no conclusion from the gap and report the
  pass@k curves, the equal-k gains and the gap as described quantities only.
- **R3 (the Yue test).** A curated problem is **reached** if the pre-RL model has at least 2
  successes judged sound (R4) among its fresh draws (16 in stage C plus up to 112 in stage D), and
  **not reached in 128** if all 128 fresh draws are used without that. Let Nc be the curated
  problems on which the final model succeeds in at least 4 of its 16 stage-C draws, and U those
  among them that are not reached in 128.
  - Verdict: "no reach found at 128 draws, as Yue et al. report for maths" if U/Nc is at most
    10 %; "reach on a substantial share" if U/Nc is at least 25 %; "mixed" in between. If Nc is
    below 10, the verdict is "too few problems to say".
  - Always reported: U split by finishing-limited or not; U as a share of all 284 screened
    problems; the final model's pass@1 on reached and not-reached problems; and the 95 % upper
    bound (exact, Clopper-Pearson) on the pre-RL per-draw success rate implied by 0 or 1 successes
    in 128 draws (2.8 % and 4.3 %).
  - "Not reached in 128" means not reached in 128 draws at this token cap. It does not mean the
    pre-RL model cannot solve the problem.
- **R4 (guessing and the cap).** Blinded readers read the pre-RL successes that decide R3. Each
  item shows the problem, the reference answer and the full response, without the model, the
  checkpoint or the problem's R3 group, mixed with final-model successes on the same problems as
  decoys so the source cannot be inferred. Labels: *sound*, *right answer through a flawed step*,
  or *guess*. Three readers per item; the majority label stands, and without a majority the item
  counts as *flawed*. Successes are read in draw order, problem by problem, until 2 are sound or
  none are left. We also report the share of the pre-RL model's draws that are truncated (and,
  separately, cut at the cap) on the not-reached problems.
- **Stage E reading (if run).** The gap pass@8 minus pass@1 "narrows" if its paired change from
  pre-RL to final has a 95 % interval below 0, "widens" if above 0, otherwise "no detectable
  change". With 40 problems this test has low power.

## Limits

- One RL run of one model: the result describes this run, not RL in general.
- The curated set is small and chosen for a large gain, so it is not representative of maths in
  general. The draws that chose it (stages A and B) are not reused in the curves (stage C) or in
  stage D, so the choice does not inflate the curves through chance highs.
- "Not reached in 128" is bounded by the draws and by the 32,768-token cap; on finishing-limited
  problems it is mostly a statement about finishing.
- Both grades can miss a correct answer stated in an unusual form (the known false negatives
  above).

## Budget

About $210 of Runpod time on H200 GPUs at $5.29 per GPU-hour (about 40 GPU-hours) for stages A to
D. Optional stages E and F only while the projected total stays at or below $280. Stop and ask
before spending more than $300.

## Changes made before any sampling (2026-12-08, after the audit)

- Unfinished draws: the `truncated` flag, ending shares per model, finishing-limited problems, and
  every R3/R4 count split by it; truncated share replaces cut share in tie-breaks and shares.
- R1 on stage A only; stage A + B only as a secondary line labelled biased.
- R2 descriptive, without a verdict; equal-k gains added; the figure shows them instead of the gap.
- R3 decision rule (Nc, U, thresholds, Clopper-Pearson bounds); "reached" counts sound successes.
- Stage D stops at 4 fresh successes not rejected by readers; reading before classification;
  128 fresh draws before "not reached".
- Stage guards from job names; exactly 16 stage-C draws per problem and checkpoint; errors instead
  of silent drops; grader failures counted per model.
- Grader edge cases (grouped digits for any single-value reference, `\pmod`, one-letter units,
  repeating decimals, multi-assignments rejected, last answer line with a value, set braces and
  `\quad` pairs).
- Optional stages E and F with their rules.
- The guessable problems and the grader's validation recorded.

## Amendments

(none)
